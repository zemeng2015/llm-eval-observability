"""Offline disclosure check. All time offsets are half-open milliseconds."""

import hashlib
import io
import struct
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evals.models import EvalCase, EvalResult, EvalRunReport, Finding, ModelResponse


class Span(BaseModel, extra="forbid", strict=True):
    source_id: str
    start_ms: int
    end_ms: int


class Claim(BaseModel, extra="forbid", strict=True):
    finding: Finding
    transcript: Span
    audio: Span


class Entry(BaseModel):
    case_id: str
    media_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    duration_ms: int
    media_sha256: str
    transcript_id: str
    transcript_version: str
    transcript_sha256: str
    expected_finding: Finding
    claim: Claim
    citations_valid: bool
    proposed_action: Literal["flag_for_review", "no_flag", "inspect_evidence"]
    outcome: Literal["tp", "tn", "fp", "fn"]


class Manifest(BaseModel):
    run_id: str
    created_at: datetime
    mode: Literal["synthetic"] = "synthetic"
    provider: str = "synthetic-cue"
    workflow_version: str = "peak-v1"
    rubric_version: str = "opening-notice-v1"
    entries: list[Entry] = Field(default_factory=list)


class Confusion(BaseModel):
    tp: int
    tn: int
    fp: int
    fn: int
    fpr: float | None
    fnr: float | None


class ErrorRates(Confusion):
    max_fpr: float
    max_fnr: float


class EvidenceReport(EvalRunReport):
    evidence_manifest: Manifest
    error_rates: ErrorRates


def verified_audio(case: EvalCase, raw: Path) -> tuple[bytes, bytes]:
    """Read once so validation and inference use exactly the same file."""
    spec = case.evidence
    if (
        not spec
        or len(case.context) != 1
        or not case.context[0].text.strip()
        or not case.context[0].document_id.strip()
    ):
        raise ValueError(f"{case.id}: need one transcript and an evidence spec")
    data = (raw / f"{spec.media_id}.wav").read_bytes()
    if hashlib.sha256(data).hexdigest() != spec.sha256:
        raise ValueError(f"{case.id}: WAV digest mismatch")
    with wave.open(io.BytesIO(data)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 8000):
            raise ValueError(f"{case.id}: expected mono PCM16 at 8 kHz")
        samples = wav.readframes(wav.getnframes())
        if wav.getnframes() != spec.duration_ms * 8 or len(samples) != spec.duration_ms * 16:
            raise ValueError(f"{case.id}: WAV duration mismatch")
    return data, samples


class SyntheticCueProvider:
    name = "synthetic-cue"

    def __init__(self, dataset_dir: Path) -> None:
        self.raw = dataset_dir / "raw"

    def generate(self, case: EvalCase) -> ModelResponse:
        start = time.perf_counter()
        _, samples = verified_audio(case, self.raw)
        spec = case.evidence
        assert spec is not None
        doc = case.context[0]
        segment = samples[spec.cue_start_ms * 16 : spec.cue_end_ms * 16]
        peak = max(abs(x) for (x,) in struct.iter_unpack("<h", segment))
        # Intentionally weak detector. No access to the expected finding in this rule.
        if "may be recorded" not in doc.text.lower():
            finding = "missing_notice"
        elif peak < 1000:
            finding = "missing_cue"
        else:
            finding = "complete"
        claim = Claim(
            finding=finding,
            transcript=Span(source_id=doc.document_id, start_ms=0, end_ms=spec.duration_ms),
            audio=Span(source_id=spec.media_id, start_ms=spec.cue_start_ms, end_ms=spec.cue_end_ms),
        )
        return ModelResponse(
            answer=claim.model_dump_json(), latency_ms=(time.perf_counter() - start) * 1000
        )


def outcome_for(positive: bool, flag: bool) -> str:
    if flag:
        return "tp" if positive else "fp"
    return "fn" if positive else "tn"


def score_claim(case: EvalCase, response: ModelResponse) -> tuple[EvalResult, Entry]:
    spec = case.evidence
    assert spec is not None
    doc = case.context[0]
    claim = Claim.model_validate_json(response.answer)
    # Exact match against validated, independent fixture windows. A valid ID
    # alone, or simply citing the entire WAV, cannot satisfy the cue check.
    valid = (
        claim.audio.source_id == spec.media_id
        and claim.audio.start_ms == spec.cue_start_ms
        and claim.audio.end_ms == spec.cue_end_ms
        and claim.transcript.source_id == doc.document_id
        and claim.transcript.start_ms == 0
        and claim.transcript.end_ms == spec.duration_ms
    )
    correct = claim.finding == spec.expected_finding
    flag = claim.finding != "complete"
    positive = spec.expected_finding != "complete"
    action = "flag_for_review" if flag else "no_flag"
    entry = Entry(
        case_id=case.id,
        media_id=spec.media_id,
        duration_ms=spec.duration_ms,
        media_sha256=spec.sha256,
        transcript_id=doc.document_id,
        transcript_version=spec.transcript_version,
        transcript_sha256=hashlib.sha256(doc.text.encode()).hexdigest(),
        expected_finding=spec.expected_finding,
        claim=claim,
        citations_valid=valid,
        proposed_action=action if valid else "inspect_evidence",
        outcome=outcome_for(positive, flag),
    )
    notes = []
    if not valid:
        notes.append("Invalid source or timestamp")
    if not correct:
        notes.append("Incorrect finding")
    return EvalResult(
        case_id=case.id,
        passed=correct and valid,
        relevance_score=float(correct),
        citation_score=float(valid),
        groundedness_score=float(correct and valid),
        latency_ms=response.latency_ms,
        notes="; ".join(notes),
    ), entry


def confusion(outcomes: list[str]) -> Confusion:
    tp, tn, fp, fn = (outcomes.count(key) for key in ("tp", "tn", "fp", "fn"))
    fpr = fp / (fp + tn) if fp + tn else None
    fnr = fn / (fn + tp) if fn + tp else None
    if tp + tn + fp + fn != len(outcomes):
        raise ValueError("Unknown classification outcome")
    return Confusion(tp=tp, tn=tn, fp=fp, fn=fn, fpr=fpr, fnr=fnr)


def apply_evidence_gate(
    report: EvalRunReport, entries: list[Entry], max_fpr: float, max_fnr: float
) -> EvidenceReport:
    outcomes = [e.outcome for e in entries]
    rates = ErrorRates(**confusion(outcomes).model_dump(), max_fpr=max_fpr, max_fnr=max_fnr)
    result = EvidenceReport(
        **report.model_dump(),
        evidence_manifest=Manifest(
            run_id=report.run_id, created_at=report.created_at, entries=entries
        ),
        error_rates=rates,
    )
    result.summary.quality_gate_passed = (
        report.summary.quality_gate_passed
        and all(e.citations_valid for e in entries)
        and rates.fpr is not None
        and rates.fpr <= max_fpr
        and rates.fnr is not None
        and rates.fnr <= max_fnr
    )
    return result
