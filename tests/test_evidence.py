import json
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evals.evidence import Claim, SyntheticCueProvider, score_claim
from evals.review import Review, review_queue
from evals.runner import app, load_cases, run_dataset
from evals.storage import save_run_report
from evals.synthetic import generate


@pytest.fixture
def data(tmp_path):
    return generate(tmp_path)


def evaluate(data, **kwargs):
    return run_dataset(data, 0, 0, SyntheticCueProvider(data.parent), **kwargs)


def test_modalities_and_labels_are_independent(data):
    cases = load_cases(data)
    provider = SyntheticCueProvider(data.parent)
    silence, cue, no_script_notice = cases[:3]
    assert silence.context[0].text == cue.context[0].text
    assert cue.evidence.sha256 == no_script_notice.evidence.sha256
    assert [Claim.model_validate_json(provider.generate(c).answer).finding for c in cases[:3]] == [
        "missing_cue",
        "complete",
        "missing_notice",
    ]
    before = provider.generate(cue).answer
    cue.evidence.expected_finding = "missing_cue"
    assert provider.generate(cue).answer == before


def test_gate_thresholds_and_counts(data):
    report = evaluate(data)
    rates = report.error_rates
    assert (rates.tp, rates.tn, rates.fp, rates.fn) == (2, 2, 1, 1)
    assert rates.fpr == rates.fnr == 1 / 3
    assert report.summary.passed_cases == 4
    assert report.summary.average_citation == 1
    assert not report.summary.quality_gate_passed
    assert not evaluate(data, max_fpr=1).summary.quality_gate_passed
    assert not evaluate(data, max_fnr=1).summary.quality_gate_passed
    assert evaluate(data, max_fpr=1 / 3, max_fnr=1 / 3).summary.quality_gate_passed
    assert not run_dataset(
        data, provider=SyntheticCueProvider(data.parent), max_fpr=1, max_fnr=1
    ).summary.quality_gate_passed


@pytest.mark.parametrize(("index", "missing"), [(0, "fpr"), (1, "fnr")])
def test_undefined_rate_blocks_gate(data, index, missing):
    data.write_text(data.read_text().splitlines()[index])
    report = evaluate(data, max_fpr=1, max_fnr=1)
    assert getattr(report.error_rates, missing) is None
    assert not report.summary.quality_gate_passed


@pytest.mark.parametrize(
    ("span", "field", "value"),
    [
        ("audio", "source_id", "other"),
        ("audio", "start_ms", 251),
        ("audio", "end_ms", 2001),
        ("audio", "end_ms", 250),
        ("transcript", "start_ms", -1),
        ("transcript", "source_id", "other"),
    ],
)
def test_bad_reference_fails_even_with_permissive_thresholds(data, span, field, value):
    class BrokenCitation(SyntheticCueProvider):
        def generate(self, case):
            response = super().generate(case)
            claim = json.loads(response.answer)
            claim[span][field] = value
            response.answer = json.dumps(claim)
            return response

    report = run_dataset(data, 0, 0, BrokenCitation(data.parent), max_fpr=1, max_fnr=1)
    assert not report.summary.quality_gate_passed
    assert report.results[0].citation_score == 0
    assert not report.results[0].passed
    assert report.evidence_manifest.entries[0].proposed_action == "inspect_evidence"
    assert report.error_rates.tp == 2  # no silent removal from confusion matrix


def test_unstructured_claim_is_rejected(data):
    case = load_cases(data)[0]
    response = SyntheticCueProvider(data.parent).generate(case)
    response.answer = '{"finding":"complete"}'
    with pytest.raises(ValueError):
        score_claim(case, response)


def test_input_integrity_and_scope(data):
    with pytest.raises(ValueError, match="evidence-only"):
        run_dataset(data)
    rows = data.read_text().splitlines()
    data.write_text(rows[0] + "\n" + rows[0])
    with pytest.raises(ValueError, match="distinct"):
        evaluate(data)
    data.write_text(rows[0].replace('"duration_ms":2000', '"duration_ms":1900'))
    with pytest.raises(ValueError, match="duration"):
        evaluate(data)
    data.write_text(rows[0])
    (data.parent / "raw/call-01.wav").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        evaluate(data)


def test_review_rechecks_sources(data):
    db = data.parent / "audit.db"
    report = evaluate(data)
    save_run_report(db, report)
    (data.parent / "raw/call-01.wav").unlink()
    data.write_text(data.read_text().replace("This call", "Another call"))
    for key in ("call-01", "call-02"):
        with pytest.raises(ValueError, match="insufficient_evidence"):
            review_queue(
                db,
                report.run_id,
                key,
                Review(reviewer="fixture", decision="confirm", reason="testing"),
            )
        decision = Review(reviewer="fixture", decision="insufficient_evidence", reason="changed")
        result = review_queue(db, report.run_id, key, decision)
        assert result[0]["verified_script"] is None
    with pytest.raises(ValueError, match="Unknown case"):
        review_queue(db, report.run_id, "unknown", decision)
    with pytest.raises(ValueError):
        Review(reviewer=" ", decision="confirm", reason="testing")


def test_cli_failed_report_and_review_are_separate(data):
    cli = CliRunner()
    db = data.parent / "history.db"
    output = data.parent / "report.json"
    command = [
        "run",
        str(data),
        "--provider",
        "synthetic-cue",
        "--history-db",
        str(db),
        "--report-path",
        str(output),
    ]
    result = cli.invoke(app, command)
    assert result.exit_code == 1, result.output
    report = json.loads(output.read_text())
    assert report == json.loads(result.output)
    assert report["evidence_manifest"]["mode"] == "synthetic"
    assert report["evidence_manifest"]["run_id"] == report["run_id"]
    assert report["evidence_manifest"]["created_at"] == report["created_at"]
    assert "This call may be recorded" not in result.output
    run_id = report["run_id"]
    queue = ["review-queue", str(db), run_id]
    items = json.loads(cli.invoke(app, queue).output)
    assert len(items) == 6
    assert all(item["review"] is None and item["verified_script"] for item in items)
    assert all("outcome" not in item and "expected_finding" not in item for item in items)
    review = [
        "review",
        str(db),
        run_id,
        "call-04",
        "--reviewer",
        "simulated",
        "--decision",
        "overturn",
        "--reason",
        "quiet cue",
    ]
    assert cli.invoke(app, review).exit_code == 0
    assert cli.invoke(app, review).exit_code == 2
    recorded = json.loads(cli.invoke(app, queue).output)[3]["review"]
    assert recorded["decision"] == "overturn" and recorded["reviewed_at"]
    with sqlite3.connect(db) as conn:
        assert json.loads(conn.execute("SELECT report_json FROM eval_runs").fetchone()[0]) == report
    relaxed = cli.invoke(
        app,
        command
        + [
            "--min-pass-rate",
            "0.66",
            "--min-average-groundedness",
            "0.66",
            "--max-fpr",
            "0.34",
            "--max-fnr",
            "0.34",
        ],
    )
    assert relaxed.exit_code == 0
    second_id = json.loads(relaxed.output)["run_id"]
    assert review_queue(db, second_id)[3]["review"] is None


def test_original_text_dataset():
    report = run_dataset(Path("datasets/sample.jsonl"))
    assert report.summary.quality_gate_passed and report.summary.passed_cases == 2
    assert "evidence_manifest" not in report.model_dump()


def test_refuse_text_provider_before_calling_it(data):
    class TextProvider:
        name = "text"

        def generate(self, case):
            pytest.fail("Evidence data must never be sent to the text provider")

    with pytest.raises(ValueError, match="synthetic-cue"):
        run_dataset(data, provider=TextProvider())


@pytest.mark.parametrize(
    "field,value",
    [
        ("cue_start_ms", -1),
        ("cue_end_ms", 250),
        ("cue_end_ms", 2001),
        ("media_id", "../outside"),
        ("expected_finding", "unknown"),
    ],
)
def test_invalid_input_is_not_a_negative(data, field, value):
    row = json.loads(data.read_text().splitlines()[0])
    row["evidence"][field] = value
    data.write_text(json.dumps(row))
    result = CliRunner().invoke(app, ["run", str(data), "--provider", "synthetic-cue"])
    assert result.exit_code == 2
