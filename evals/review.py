"""Local, single-decision review log. Never update the scored report."""

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evals.evidence import Entry, EvidenceReport
from evals.models import EvalCase


class Review(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    reviewer: str = Field(min_length=1)
    decision: Literal["confirm", "overturn", "insufficient_evidence"]
    reason: str = Field(min_length=1)


def verified_script(dataset: Path, item: Entry) -> str | None:
    """Only expose text when both local sources still match the run."""
    try:
        audio = dataset.parent / "raw" / f"{item.media_id}.wav"
        if hashlib.sha256(audio.read_bytes()).hexdigest() != item.media_sha256:
            return None
        for line in dataset.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            case = EvalCase.model_validate_json(line)
            if case.id == item.case_id and len(case.context) == 1:
                doc = case.context[0]
                if (
                    doc.document_id == item.transcript_id
                    and hashlib.sha256(doc.text.encode()).hexdigest() == item.transcript_sha256
                ):
                    return doc.text
    except (OSError, ValueError):
        return None
    return None


def review_queue(
    db: Path, run_id: str, case_id: str | None = None, review: Review | None = None
) -> list[dict]:
    if not db.is_file():
        raise ValueError("History database not found")
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT report_json FROM eval_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not row or "evidence_manifest" not in json.loads(row[0]):
            raise ValueError("Unknown evidence run")
        report = EvidenceReport.model_validate_json(row[0])
        entries = report.evidence_manifest.entries
        if case_id is not None:
            entries = [item for item in entries if item.case_id == case_id]
            if not entries:
                raise ValueError("Unknown case in this run")
        scripts = {
            item.case_id: verified_script(Path(report.dataset_path), item) for item in entries
        }
        conn.execute(
            """CREATE TABLE IF NOT EXISTS evidence_reviews (
                run_id TEXT NOT NULL, case_id TEXT NOT NULL, review_json TEXT NOT NULL,
                PRIMARY KEY (run_id, case_id)
            )"""
        )
        if review is not None:
            if case_id is None:
                raise ValueError("Review requires a case ID")
            if review.decision != "insufficient_evidence" and (
                not entries[0].citations_valid or scripts[case_id] is None
            ):
                raise ValueError("Missing or invalid evidence requires insufficient_evidence")
            record = {**review.model_dump(), "reviewed_at": datetime.now(UTC).isoformat()}
            try:
                conn.execute(
                    "INSERT INTO evidence_reviews VALUES (?, ?, ?)",
                    (run_id, case_id, json.dumps(record)),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Already reviewed") from exc
        reviews = dict(
            conn.execute(
                "SELECT case_id, review_json FROM evidence_reviews WHERE run_id = ?", (run_id,)
            )
        )
    # Include negative proposals for miss audits. Hide the evaluation labels.
    return [
        {
            "run_id": run_id,
            "mode": report.evidence_manifest.mode,
            "rubric_version": report.evidence_manifest.rubric_version,
            **item.model_dump(exclude={"outcome", "expected_finding"}),
            "verified_script": scripts[item.case_id],
            "review": json.loads(reviews[item.case_id]) if item.case_id in reviews else None,
        }
        for item in entries
    ]
