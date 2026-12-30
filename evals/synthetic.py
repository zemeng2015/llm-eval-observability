"""Generate six local, non-speech WAVs and a time-aligned JSONL dataset."""

import argparse
import hashlib
import struct
import wave
from pathlib import Path

from evals.models import DisclosureInput, EvalCase

NOTICE = "This call may be recorded."
# Script, cue frequency (Hz), peak amplitude, explicit synthetic reference label.
# The fictional rubric accepts an audible 500 Hz cue, including the quiet one.
FIXTURES = [
    (NOTICE, 0, 0, "missing_cue"),
    (NOTICE, 500, 6000, "complete"),
    ("Welcome to support.", 500, 6000, "missing_notice"),
    (NOTICE, 500, 600, "complete"),  # missed by the amplitude heuristic
    (NOTICE, 1000, 6000, "missing_cue"),  # loud but wrong tone
    ("Hello. " + NOTICE, 500, 3000, "complete"),
]


def generate(directory: Path) -> Path:
    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (script, hz, peak, expected) in enumerate(FIXTURES, 1):
        key = f"call-{i:02}"
        path = raw / f"{key}.wav"
        # A half-second square wave in a two-second, mono 8 kHz effects track.
        start = 250 if i <= 3 else 1000
        samples = [0] * 16000
        for n in range(4000):
            samples[start * 8 + n] = peak if (n * hz * 2 // 8000) % 2 == 0 else -peak
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "NONE"))
            wav.writeframes(struct.pack("<16000h", *samples))
        case = EvalCase(
            id=key,
            question="Is the opening recording notice or its required cue missing?",
            context=[{"document_id": f"{key}-script", "text": script}],
            evidence=DisclosureInput(
                media_id=key,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                duration_ms=2000,
                transcript_version="script-v1",
                cue_start_ms=start,
                cue_end_ms=start + 500,
                expected_finding=expected,
            ),
        )
        rows.append(case.model_dump_json(exclude_unset=True))
    dataset = directory / "calls.jsonl"
    dataset.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(generate(parser.parse_args().directory))
