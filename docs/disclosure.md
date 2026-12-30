# A reviewable recording notice

This offline example implements one idea from
[A transcript is not the whole record](https://github.com/zemeng2015/zack-ai-homepage/commit/b8c485501eb5487d323f9f9182ba1c5a32318853).
Propose a review when an opening script omits the recording notice or its
synchronized effects track lacks the prescribed chime. This is a fictional
product rule, with no legal or customer consequence.

## Try it

From the repository root, in a Python 3.11+ virtual environment, run the following
commands. The generator writes six two-second mono PCM16 WAVs in `raw/` and a
sibling `calls.jsonl`. Re-running it replaces the demo inputs.

```bash
python -m pip install -e ".[dev]"
python -m evals.synthetic runs/disclosure
python -m evals.runner run runs/disclosure/calls.jsonl --provider synthetic-cue \
  --report-path runs/disclosure/report.json --history-db runs/disclosure/history.db
```

**Exit 1 is intentional.** Both the report and SQLite history are written before the
gate fails. Run `python -m pytest -q` and `python -m ruff check .` for the same
checks as CI. Tests cover both gate outcomes. The original text dataset and
providers still use the original scoring path.

## What the detector sees

Each script covers [0, 2000) ms. The scripted words represent the agent channel.
The WAV contains only the IVR sound channel. No speech was recognized. The
fixture supplies the cue window, so this tests citation validation, not autonomous
localization. All offsets are milliseconds from the start, end exclusive.

The synthetic rubric accepts the phrase “may be recorded” plus a 500 Hz tone
throughout the specified 500 ms interval, including the quiet example. The
reference findings are declared separately in `evals/synthetic.py`. The deliberately
weak `peak-v1` rule looks for the phrase and peak amplitude of at least 1000.
It ignores frequency. A positive means a suspected omission.

| Call | Script notice | Cue | Reference | Rule outcome |
| --- | --- | --- | --- | --- |
| 01 | Yes | Silence | Missing cue | TP |
| 02 | Yes | 500 Hz | Complete | TN |
| 03 | No | 500 Hz | Missing notice | TP |
| 04 | Yes | Quiet 500 Hz | Complete | FP |
| 05 | Yes | 1000 Hz | Missing cue | FN |
| 06 | Yes | 500 Hz | Complete | TN |

Compare calls 01 and 02 for identical words with different sound, and 02 and
03 for identical audio with different words. For 04 and 05 listen at 1.0–1.5 s.
These engineered outcomes verify accounting only. Six synthetic cases cannot
estimate a model's performance on calls.

## Follow the evidence

The JSON report contains `evidence_manifest` and `error_rates`. The manifest joins
the run ID and UTC timestamp to a provider, workflow version, rubric version,
case IDs, media IDs, duration, script version, SHA-256 digests, claimed findings,
two source spans, proposed actions and synthetic reference labels. Look up a WAV
as `raw/<media_id>.wav` beside the dataset. Script hashes cover UTF-8 text.
Reports store references and derived fields. Raw audio and scripts stay outside
the report and the database. Keep free-form review reasons free of sensitive data.

The loader checks input windows. The provider checks WAV digest, duration and
format. Malformed inputs abort the run. Wrong source IDs or non-exact windows
on a structured prediction score zero for citations and block the gate, even
with permissive thresholds. A correctly located citation can still support a
wrong classification. Here relevance means exact finding match and groundedness
requires both the finding and references to match.

The confusion matrix counts all original binary proposals before any review,
including proposals with bad citations. FPR = FP / (FP + TN) and
FNR = FN / (FN + TP). A missing class yields JSON `null` for that rate and
fails the gate. Both maxima default to zero, on top of the existing 0.8 minimum
pass rate and groundedness. To exercise exit 0 with the same imperfect detector,
append `--max-fpr 0.34 --max-fnr 0.34 --min-pass-rate 0.66 --min-average-groundedness 0.66`
to the run command. These example limits are for testing only.

## Review a proposal

Use the same working directory as the run so its relative dataset path resolves.
The queue includes unflagged calls to allow auditing misses. It hides reference
labels and displays verified text. Open the referenced WAV locally before deciding.
The following Bash example records a **simulated** disagreement for call 04.

```bash
DB=runs/disclosure/history.db
RID=$(python -c 'import json; print(json.load(open("runs/disclosure/report.json"))["run_id"])')
python -m evals.runner review-queue "$DB" "$RID"
python -m evals.runner review "$DB" "$RID" call-04 --reviewer simulated-reviewer \
  --decision overturn --reason "A quiet 500 Hz cue is present at 1000-1500 ms."
python -m evals.runner review-queue "$DB" "$RID"
python -m evals.runner history "$DB"
```

A null review is pending. Use `confirm`, `overturn` or `insufficient_evidence`.
Missing or changed sources and invalid citations allow only the last decision.
The CLI records one reviewer, reason and UTC timestamp per (run, case) in
`evidence_reviews`. It never rewrites `eval_runs.report_json`, adjusts scores,
or takes an external action. Start a new run for a fresh queue.

## Compare with a local model

Follow the [paired inference guide](paired-inference.md) to run the same files
through Gemma 4 E2B. Its metrics are independent of the peak detector above.

## Scope

Use trusted synthetic files only. Local SQLite and self-reported reviewer names
provide no authentication, encryption, tamper-proof audit or retention controls.
Delete the generated demo directory to remove its local data. No new dependencies
are needed. The existing OpenAI adapter sends text only and the runner rejects it
for these cases. A real study would require authorized representative recordings,
controlled access and deletion, a media-capable adapter isolated from the labels,
independent adjudication, and a held-out comparison against a text-only baseline.
