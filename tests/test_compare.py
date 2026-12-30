import base64
import hashlib
import json
from pathlib import Path

import pytest

from evals import compare
from evals.synthetic import generate


def reply(body, finding, tokens):
    return {
        "model": body["model"],
        "id": "test-only",
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps({"finding": finding})}}
        ],
        "usage": {"prompt_tokens": tokens},
    }


def test_pairing_payload_and_error_rates(tmp_path, monkeypatch):
    dataset = generate(tmp_path)
    calls = []
    audio_answers = iter(
        ["missing_cue", "no_flag", "missing_notice", "missing_cue", "no_flag", "no_flag"]
    )

    def fake(port, body):
        assert port == 9988
        assert body["model"] == "unit-test"
        calls.append(body)
        parts = body["messages"][0]["content"]
        if len(parts) == 2:
            return reply(body, next(audio_answers), 120)
        return reply(body, "missing_notice" if "Welcome" in parts[0]["text"] else "no_flag", 100)

    monkeypatch.setattr(compare, "complete", fake)
    result = compare.compare(dataset, "unit-test", 9988)
    assert len(calls) == 12
    assert result["pairs"] == 6
    for i, line in enumerate(dataset.read_text().splitlines()):
        row = json.loads(line)
        pair = calls[2 * i : 2 * i + 2]
        if i % 2:
            pair.reverse()
        plain, audio = pair
        assert row["id"] not in json.dumps(pair)
        assert "expected_finding" not in json.dumps(pair)
        parts = audio["messages"][0]["content"]
        track = parts.pop()
        assert audio == plain and len(parts) == 1
        assert parts[0]["text"] == compare.PROMPT + json.dumps(row["context"][0]["text"])
        assert track["type"] == "input_audio"
        assert track["input_audio"]["format"] == "wav"
        assert (
            base64.b64decode(track["input_audio"]["data"])
            == (tmp_path / "raw" / (row["id"] + ".wav")).read_bytes()
        )
    assert result["rates"]["text_only"] == {
        "tp": 1,
        "fp": 0,
        "tn": 3,
        "fn": 2,
        "fpr": 0,
        "fnr": 2 / 3,
    }
    assert result["rates"]["audio_text"] == {
        "tp": 2,
        "fp": 1,
        "tn": 2,
        "fn": 1,
        "fpr": 1 / 3,
        "fnr": 1 / 3,
    }
    assert result["audio_minus_text"] == {"fpr": 1 / 3, "fnr": -1 / 3}


@pytest.mark.parametrize("fault", ["ignored", "invalid", "wrong_model", "incomplete", "offline"])
def test_no_silent_fallback(tmp_path, monkeypatch, fault):
    def fake(port, body):
        response = reply(body, "no_flag", 10)
        if fault == "invalid":
            response["choices"][0]["message"]["content"] = '{"finding":"unknown"}'
        elif fault == "wrong_model":
            response["model"] = "different"
        elif fault == "incomplete":
            response["choices"][0]["finish_reason"] = "length"
        elif fault == "offline":
            raise ConnectionError("server unavailable")
        return response

    monkeypatch.setattr(compare, "complete", fake)
    dataset = generate(tmp_path)
    target = tmp_path / "result.json"
    monkeypatch.setattr("sys.argv", ["compare", str(dataset), "--report-path", str(target)])
    with pytest.raises((ValueError, ConnectionError)):
        compare.main()
    assert not target.exists()


def test_verify_all_inputs_before_inference(tmp_path, monkeypatch):
    dataset = generate(tmp_path)
    monkeypatch.setattr(compare, "complete", lambda *args: pytest.fail("unexpected request"))
    (tmp_path / "raw/call-06.wav").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="digest"):
        compare.compare(dataset, "test", 8080)
    dataset.write_text(dataset.read_text() * 2)
    with pytest.raises(ValueError, match="unique"):
        compare.compare(dataset, "test", 8080)


def test_published_run_matches_fixtures_and_counts(tmp_path):
    """Audit the stored run, without invoking a model or asserting future predictions."""
    report = json.loads(Path("runs/gemma-disclosure.json").read_text(encoding="utf-8"))
    cases = compare.load_cases(generate(tmp_path))
    rows = report["cases"]
    assert report["pairs"] == len(rows) == len(cases)
    for row, case in zip(rows, cases, strict=True):
        assert row["case_id"] == case.id
        assert row["expected_finding"] == case.evidence.expected_finding
        assert row["media_sha256"] == case.evidence.sha256
        assert row["script_sha256"] == hashlib.sha256(case.context[0].text.encode()).hexdigest()
        assert row["audio_text"]["prompt_tokens"] > row["text_only"]["prompt_tokens"]
    for arm in compare.ARMS:
        counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        for row in rows:
            flag = row[arm]["finding"] != "no_flag"
            positive = row["expected_finding"] != "complete"
            outcome = ("t" if flag == positive else "f") + ("p" if flag else "n")
            assert row[arm]["outcome"] == outcome
            counts[outcome] += 1
        assert report["rates"][arm] == {
            **counts,
            "fpr": counts["fp"] / 3,
            "fnr": counts["fn"] / 3,
        }
    for key in ("fpr", "fnr"):
        assert report["audio_minus_text"][key] == (
            report["rates"]["audio_text"][key] - report["rates"]["text_only"][key]
        )
