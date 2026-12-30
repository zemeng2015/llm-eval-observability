import json
import uuid
import wave
from pathlib import Path
from typing import Annotated

import typer

from evals.evidence import SyntheticCueProvider, apply_evidence_gate, score_claim
from evals.models import EvalCase, EvalResult, EvalRunReport, EvalSummary
from evals.providers import EvalProvider, get_provider
from evals.review import Review, review_queue
from evals.runner_utils import average, percentile
from evals.scorers import score_response
from evals.storage import list_run_summaries, save_run_report

app = typer.Typer()


@app.command()
def run(
    dataset_path: Path,
    report_path: Annotated[
        Path | None,
        typer.Option(
            "--report-path",
            help="Write a JSON report with summary metrics and per-case results.",
        ),
    ] = None,
    min_pass_rate: float = typer.Option(
        0.8,
        "--min-pass-rate",
        help="Quality gate threshold for the case pass rate.",
    ),
    min_average_groundedness: float = typer.Option(
        0.8,
        "--min-average-groundedness",
        help="Quality gate threshold for average groundedness.",
    ),
    provider_name: str = typer.Option(
        "dataset-candidate",
        "--provider",
        help="Answer provider to evaluate. Use dataset-candidate for local JSONL answers.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="Provider model name. Used by provider implementations such as openai.",
    ),
    history_db: Annotated[
        Path | None,
        typer.Option(
            "--history-db",
            help="Persist the run summary and full report JSON to a SQLite database.",
        ),
    ] = None,
    max_fpr: Annotated[float, typer.Option(min=0, max=1, help="Evidence runs only.")] = 0.0,
    max_fnr: Annotated[float, typer.Option(min=0, max=1, help="Evidence runs only.")] = 0.0,
) -> None:
    try:
        provider = get_provider(provider_name, model, dataset_dir=dataset_path.parent)
        report = run_dataset(
            dataset_path,
            min_pass_rate,
            min_average_groundedness,
            provider,
            max_fpr=max_fpr,
            max_fnr=max_fnr,
        )
    except (ValueError, OSError, wave.Error, EOFError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    if history_db:
        save_run_report(history_db, report)

    typer.echo(report.model_dump_json(indent=2))

    if not report.summary.quality_gate_passed:
        raise typer.Exit(code=1)


@app.command()
def history(
    history_db: Annotated[Path, typer.Argument(help="SQLite database created by --history-db.")],
    limit: int = typer.Option(10, "--limit", help="Number of recent runs to show."),
) -> None:
    typer.echo(json.dumps(list_run_summaries(history_db, limit), indent=2))


@app.command("review-queue")
def show_queue(history_db: Path, run_id: str) -> None:
    """Inspect proposals and any recorded reviews for an evidence run."""
    try:
        typer.echo(json.dumps(review_queue(history_db, run_id), indent=2))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def review(
    history_db: Path,
    run_id: str,
    case_id: str,
    *,
    reviewer: Annotated[str, typer.Option()],
    decision: Annotated[str, typer.Option(help="confirm, overturn or insufficient_evidence")],
    reason: Annotated[str, typer.Option()],
) -> None:
    """Record one human decision without changing the prediction or any external system."""
    try:
        item = Review(reviewer=reviewer, decision=decision, reason=reason)
        typer.echo(json.dumps(review_queue(history_db, run_id, case_id, item), indent=2))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def run_dataset(
    dataset_path: Path,
    min_pass_rate: float = 0.8,
    min_average_groundedness: float = 0.8,
    provider: EvalProvider | None = None,
    *,
    max_fpr: float = 0.0,
    max_fnr: float = 0.0,
) -> EvalRunReport:
    cases = load_cases(dataset_path)
    provider = provider or get_provider("dataset-candidate")
    evidence_mode = isinstance(provider, SyntheticCueProvider)
    if any((c.evidence is not None) != evidence_mode for c in cases):
        raise ValueError("Use --provider synthetic-cue with an evidence-only dataset")
    if evidence_mode:
        if (
            not cases
            or any(not c.id.strip() for c in cases)
            or len({c.id for c in cases}) != len(cases)
        ):
            raise ValueError("Evidence runs require nonempty data and distinct case IDs")
        if not 0 <= max_fpr <= 1 or not 0 <= max_fnr <= 1:
            raise ValueError("Error rate limits must be in [0,1]")
    results = []
    entries = []

    for case in cases:
        response = provider.generate(case)
        if evidence_mode:
            result, entry = score_claim(case, response)
            entries.append(entry)
            results.append(result)
            continue
        results.append(
            score_response(
                case,
                response.answer,
                response.citations,
                latency_ms=response.latency_ms,
                estimated_cost_usd=response.estimated_cost_usd,
            )
        )

    summary = summarize(results, min_pass_rate, min_average_groundedness)
    report = EvalRunReport(
        run_id=str(uuid.uuid4()),
        dataset_path=str(dataset_path),
        summary=summary,
        results=results,
    )
    if evidence_mode:
        return apply_evidence_gate(report, entries, max_fpr, max_fnr)
    return report


def load_cases(dataset_path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            cases.append(EvalCase.model_validate_json(line))
        except ValueError as exc:
            raise typer.BadParameter(f"Invalid JSONL at line {line_number}: {exc}") from exc
    return cases


def summarize(
    results: list[EvalResult],
    min_pass_rate: float,
    min_average_groundedness: float,
) -> EvalSummary:
    total_cases = len(results)
    passed_cases = sum(1 for result in results if result.passed)
    pass_rate = passed_cases / total_cases if total_cases else 0.0
    average_groundedness = average([result.groundedness_score for result in results])

    return EvalSummary(
        total_cases=total_cases,
        passed_cases=passed_cases,
        pass_rate=pass_rate,
        average_relevance=average([result.relevance_score for result in results]),
        average_groundedness=average_groundedness,
        average_citation=average([result.citation_score for result in results]),
        average_json_validity=average([result.json_validity_score for result in results]),
        total_estimated_cost_usd=sum(result.estimated_cost_usd for result in results),
        p95_latency_ms=percentile([result.latency_ms for result in results], 0.95),
        quality_gate_passed=pass_rate >= min_pass_rate
        and average_groundedness >= min_average_groundedness,
    )


if __name__ == "__main__":
    app()
