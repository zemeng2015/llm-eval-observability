"""Paired inference on synthetic scripts and WAVs using a local llama-server."""

import argparse
import base64
import hashlib
import json
import uuid
from datetime import UTC, datetime
from http.client import HTTPConnection
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from evals.evidence import confusion, outcome_for, verified_audio
from evals.runner import load_cases

PROMPT = """Check one fictional call opening. The script represents speech.
If the script lacks 'may be recorded', return missing_notice.
If a separate audio track is attached, it contains only system sounds, not speech.
It must contain a 500 Hz beep lasting half a second anywhere in the clip.
A quiet 500 Hz beep qualifies. Silence or a different frequency means missing_cue.
If no audio is attached, judge the script alone; unavailable audio is not proof
of a missing cue. Return no_flag when no violation is observed.
Reply only with JSON containing one key, finding.
Script: """
SETTINGS = {"temperature": 0, "seed": 42, "max_tokens": 64, "cache_prompt": False}
ARMS = ("text_only", "audio_text")


class Prediction(BaseModel, extra="forbid"):
    finding: Literal["missing_notice", "missing_cue", "no_flag"]


def request_body(model: str, script: str, wav: bytes | None) -> dict:
    # Keep labels, source names, hashes, timestamps and other predictions out of both prompts.
    content = [{"type": "text", "text": PROMPT + json.dumps(script, ensure_ascii=False)}]
    if wav is not None:
        content.append(
            {
                "type": "input_audio",
                "input_audio": {"format": "wav", "data": base64.b64encode(wav).decode("ascii")},
            }
        )
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "json_schema": Prediction.model_json_schema(),
        **SETTINGS,
    }


def complete(port: int, body: dict) -> dict:
    # Loopback only. Do not consult cloud credentials or follow redirects.
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"llama-server returned HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


def predict(port: int, body: dict) -> dict:
    response = complete(port, body)
    if response["model"] != body["model"]:
        raise ValueError("Unexpected model alias")
    (choice,) = response["choices"]
    if choice["finish_reason"] != "stop":
        raise ValueError("Incomplete model response")
    output = Prediction.model_validate_json(choice["message"]["content"])
    return {
        "finding": output.finding,
        "completion_id": response["id"],
        "prompt_tokens": response["usage"]["prompt_tokens"],
    }


def compare(dataset: Path, model: str, port: int) -> dict:
    cases = load_cases(dataset)
    if (
        not cases
        or any(not c.id.strip() for c in cases)
        or len({c.id for c in cases}) != len(cases)
    ):
        raise ValueError("Expected nonempty, unique case IDs")
    inputs = [verified_audio(case, dataset.parent / "raw")[0] for case in cases]
    rows = []
    for index, (case, wav) in enumerate(zip(cases, inputs, strict=True)):
        spec = case.evidence
        assert spec is not None
        script = case.context[0].text
        row = {
            "case_id": case.id,
            "expected_finding": spec.expected_finding,
            "media_sha256": spec.sha256,
            "script_sha256": hashlib.sha256(script.encode()).hexdigest(),
        }
        for arm in ARMS if index % 2 == 0 else reversed(ARMS):
            body = request_body(model, script, wav if arm == "audio_text" else None)
            result = predict(port, body)
            result["outcome"] = outcome_for(
                spec.expected_finding != "complete", result["finding"] != "no_flag"
            )
            row[arm] = result
        if row["audio_text"]["prompt_tokens"] <= row["text_only"]["prompt_tokens"]:
            raise ValueError(f"{case.id}: no additional audio tokens detected")
        rows.append(row)
    rates = {arm: confusion([r[arm]["outcome"] for r in rows]).model_dump() for arm in ARMS}
    delta = {}
    for metric in ("fpr", "fnr"):
        text, audio = (rates[arm][metric] for arm in ARMS)
        delta[metric] = None if text is None or audio is None else audio - text
    return {
        "run_id": str(uuid.uuid4()),
        "created_at": datetime.now(UTC).isoformat(),
        "inference": "llama-server",
        "model": model,
        "inputs": "synthetic",
        "rubric_version": "opening-notice-v1",
        "prompt": PROMPT,
        "settings": SETTINGS,
        "pairs": len(rows),
        "rates": rates,
        "audio_minus_text": delta,
        "cases": rows,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--model", default="gemma-4-E2B-it-Q4_0")
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument("--report-path", type=Path, required=True)
    args = cli.parse_args()
    if args.report_path.exists():
        cli.error("Choose a new report path to preserve previous results")
    report = compare(args.dataset, args.model, args.port)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    with args.report_path.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report["rates"], indent=2))


if __name__ == "__main__":
    main()
