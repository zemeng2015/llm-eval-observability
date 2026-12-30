# Paired disclosure evaluation

Run the same local audio-capable model twice on each of the six
[synthetic fixtures](disclosure.md). The text arm receives the scripted words.
The audio arm receives the identical prompt plus the original two-second WAV
as base64 `input_audio`. The WAV is the effects channel only. It has no speech.

## Observed results, 2026-12-30

[Recorded model outputs](../runs/gemma-disclosure.json) cover 12 independent
completions on six pairs. The two arms made the same decision on every case.

| Input | TP | TN | FP | FN | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Script | 1 | 3 | 0 | 2 | 0/3 | 2/3 |
| Script + WAV | 1 | 3 | 0 | 2 | 0/3 | 2/3 |

Both arms caught the missing script notice (03). Neither flagged silence (01)
or the 1000 Hz distractor (05). The server logged six decoded audio batches
of 50 audio tokens each. Each audio prompt used 52 extra input tokens including
delimiters. This run showed no gain from adding audio. The experiment cannot
isolate the cause or establish equivalence. Each rate has only three examples
in its denominator, and the task measures synthetic cue detection, not speech
recognition, real call quality or compliance.

## Reproduce

Use the Python environment from the main README. The recorded run used
[llama.cpp b13833](https://github.com/ggml-org/llama.cpp/releases/tag/b13833)
on CPU and these [Gemma 4 E2B files](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/2a8538c2e2d4687953a86c422c7c623cfd022880).
Keep the weights outside the repository. Verify SHA-256 before use.

| File | SHA-256 |
| --- | --- |
| gemma-4-E2B-it-Q4_0.gguf | `8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52` |
| mmproj-gemma-4-E2B-it-Q8_0.gguf | `042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429` |

Start the server from the weights directory with `llama-server` on PATH.

```bash
llama-server -m gemma-4-E2B-it-Q4_0.gguf --mmproj mmproj-gemma-4-E2B-it-Q8_0.gguf \
  --alias gemma-4-E2B-it-Q4_0 --host 127.0.0.1 --port 8080 \
  -c 2048 -np 1 -t 1 -tb 2 --poll 0 --reasoning off --jinja
```

In a second terminal at the repository root, run the following commands.

```bash
python -m evals.synthetic runs/disclosure
python -m evals.compare runs/disclosure/calls.jsonl \
  --report-path runs/disclosure/paired.json
```

Choose an unused output path for each run. The paired CLI uses loopback only,
does not require an API key and stops on an incomplete pair. It reuses the JSONL
loader, byte validation and confusion matrix from the offline demo. It reports
classification results separately from the heuristic's SQLite review queue.
No evidence window is attributed to the model. The model predicts one finding,
without seeing the gold label, time window, file name or the other arm's answer.

## Protocol

Each call is independent. Arm order alternates across cases. The common prompt
treats unavailable audio as unknown. Missing script language alone can trigger
a text-only flag. With audio, the same rubric also checks for a 500 Hz cue.
Both arms are scored against the same full reference labels. Either kind of
omission is a positive. A correct flag with the wrong reason still counts as
a binary TP. Inspect each finding separately for reason accuracy.

FPR is FP / (TN + FP). FNR is FN / (TP + FN). A missing denominator yields null.
Deltas subtract text-only rates from audio-plus-text rates. More prompt tokens
in the audio arm are a transport check, not proof of accurate sound recognition.
The server's audio input is experimental. Unit tests mock completions and run
without a model. The command above performs actual inference.
