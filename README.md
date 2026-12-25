# Distillation Studio

A local app for fine-tuning small language models on small datasets and finding out whether it worked. It is meant for
exploratory projects: a few hundred to a few thousand examples, one task, quick comparisons between versions.

1. **Collect data.** Import CSV, TSV, JSON or JSONL, or have a large model write examples or answer your inputs.
2. **Split** into training, preference and test sets. Repeated inputs always land in the same set.
3. **Train** a LoRA adapter on a Hugging Face model, a model folder on your computer, or an earlier version.
   Training runs on your computer or on a rented RunPod GPU.
4. **Compare** answers blind, against your reference answers and against the original model.
5. **Preference tune** (DPO), optionally, using the comparisons from the preference set.

Runs on Linux and macOS. Your browser is the interface; nothing is hosted.

## Install

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and Node.js 22 or newer (only to build the interface).

```bash
npm --prefix web install
npm --prefix web run build
uv run distillation-studio
```

The app opens at `http://127.0.0.1:8765`. The link printed in the terminal signs you in.

## Set up

| For | You need |
|---|---|
| Writing examples and judging with Claude | `ant auth login   # or set ANTHROPIC_API_KEY`, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart |
| Writing and judging with an open model | Any OpenAI-compatible server, such as Ollama, vLLM or LM Studio |
| Training on RunPod | A RunPod API key |
| Training on this computer | **Settings → Install training libraries**, and ideally an NVIDIA GPU |
| Models that need approval | A Hugging Face token |

Keys can be environment variables (`ANTHROPIC_API_KEY`, `RUNPOD_API_KEY`, `HF_TOKEN`, `OPENAI_API_KEY`) or saved in
Settings, which stores them in a file only your user account can read.

Claude Opus 5.6, the default writer and judge, requires 30-day data retention. If your organisation has zero data
retention, choose another model. Requests to Opus and Sonnet use Anthropic's server-side fallback, so if a safety
classifier declines one, another Claude model may answer it. The model that judged each answer is recorded.

## Where your data goes

- Imported data stays on your computer until you use a hosted model or train on RunPod.
- Generating, answering and judging send the examples involved to the model you chose in Settings.
- RunPod training sends the training, preference and test data to the rented machine, which is deleted afterwards.
- Anthropic's terms restrict using Claude's output to build competing models. Check that they fit your client's use.

## What RunPod can cost

The app shows the hourly price and the most a run can cost before you confirm. It deletes the GPU when the job finishes,
fails or is stopped. If the app closes, it reconnects to the running job, or cleans up, when it next starts. RunPod also
stops the machine at your time limit, even if your computer is off. If a shutdown ever fails, the run shows a warning
with a link to check.

## Reading the results

- Only the test set is used for scores. Preference tuning trains only on preference-set comparisons.
- "Matched or beat" counts wins and ties. The range next to it is a 95% interval: with 20 test inputs it is wide, so
  small differences between versions may mean nothing.
- The judge is a language model. Prefer a judge from a different family than the model that wrote your data, and read
  some answers yourself.

## What has been tested

Verified on Linux: import, split, fine-tuning, preference tuning and comparison, end to end with a 135M-parameter model
on a CPU. The RunPod path has been run against a local stand-in, and its requests checked against RunPod's published API
schema.

Not yet verified: training on a real NVIDIA GPU (including 4-bit loading), a real RunPod rental, macOS and Apple GPUs,
and live Claude requests. Try the first RunPod run with a small model and a short time limit.

## Development

```bash
uv run pytest            # backend tests
uv run ruff check src tests
npm --prefix web run check
```

| Path | What it is |
|---|---|
| `src/studio/server.py` | HTTP API and access checks |
| `src/studio/training.py` | Takes a run from files to results |
| `src/studio/compute/` | Where jobs run. A new provider is one class with the five methods in `base.py` |
| `src/studio/worker/` | Self-contained scripts that run beside the GPU: `train.py` and the pod's `agent.py` |
| `src/studio/datasets.py`, `generate.py`, `judge.py` | Data, writing, and scoring |
| `web/` | React interface |

Data lives in `~/.local/share/distillation-studio` (Linux) or `~/Library/Application Support/distillation-studio`
(macOS). Set `STUDIO_HOME` to use another folder. To work on the interface, run the app, then `npm --prefix web run dev`
and open `http://localhost:5173` after signing in at `http://localhost:8765`.
