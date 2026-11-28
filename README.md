# Vietnamese Voice-Controlled LLM Agent

Solution for the **Zalo AI Challenge 2026** voice-agent task: turn a spoken Vietnamese request (possibly the latest turn of a multi-turn conversation) plus app context into an executable sequence of tool calls against a simulated phone environment.

```
audio (.wav, 16 kHz) ──► ASR (PhoWhisper-medium + LoRA) ──► text normalization
                                                              │
        app context + tool schemas + dialogue history ────────┤
                                                              ▼
                                   LLM agent (Qwen2.5-3B-Instruct + QLoRA)
                                       │  one tool call per step
                                       ▼
                         env.validate ──► env.call ──► tool result ──┐
                                       ▲                             │
                                       └─────── fed back to LLM ◄────┘
                                       │
                                       ▼
                    env.get_tool_calls() + env.get_state_hash() → submission.jsonl
```

## Task constraints (from the competition rules)

- Whole system < 6B parameters, LLM < 5B with ≤ 16K context (this system: PhoWhisper-medium ≈ 0.77B + Qwen2.5-3B ≈ 3.1B).
- ≤ 30 s per sample, fully offline, deterministic decoding (greedy / temperature 0, fixed seeds).
- App data may only be accessed through the organisers' `zaic_tools` (`validate`, `call`, `get_tool_calls`, `get_state_hash`); `state.json` is never read.
- Scoring compares the tool calls and the final state hash.

## Method

**ASR** (`src/fine_tune_asr.py`, `src/asr_module.py`)
- PhoWhisper-medium fine-tuned with LoRA (r=32, α=64; `q/k/v/out_proj`, `fc1`, `fc2`), bf16, 3 epochs, lr 1e-4.
- Labels are built explicitly as `<|startoftranscript|><|vi|><|transcribe|><|notimestamps|> … <|endoftext|>`; the best epoch is chosen by **validation WER** on a sample-level 10% split (the base model's WER is measured first as a reference), then the adapter is merged and saved as a full model.
- Training data also includes audio of earlier user turns found in `history`.

**Text normalization** (`src/prompt_builder.py: normalize_transcript`)
- Runs of ≥ 4 spoken digits become digit strings (`ba một năm hai tám bảy` → `315287`).
- Spoken e-mail addresses are rebuilt (`team chấm qa a còng example chấm test` → `team.qa@example.test`).
- Applied identically at training and inference time.

**Agent** (`src/prompt_builder.py`, `src/llm_agent.py`, `main.py`)
- Prompt contains only the tools listed in the sample's `installed_apps` (compact one-line schemas with `kind`, `required`, `x-ref`, `x-one-of`, return summary) and the user context.
- The loop emits one call at a time, runs `env.validate`, then `env.call`, and appends the result to the dialogue. On a failed validation it feeds the error back and forces a new `<tool_call>` (max 2 retries). It stops when the model answers in text, on `sys.ask_missing_info`, on a repeated call, after 8 steps, or after a 24 s budget.
- Earlier turns of the conversation are included **with their tool calls and tool results**, so follow-ups such as "book that one" can resolve IDs from previous results.
- Arguments equal to `null` are dropped (the reference trajectories never pass nulls).

**LLM fine-tuning** (`build_sft_data.py`, `train_llm_sft.py`)
- Qwen2.5-3B-Instruct with QLoRA (4-bit NF4, LoRA r=32 on all linear layers, lr 2e-4, cosine schedule, gradient accumulation 16, max length 8192).
- Every training sample becomes a multi-step conversation: `user → assistant(call) → tool(result) → … → assistant("Đã xong.")`, built from the gold `tool_calls` and `tool_results`. The loss is computed on assistant tokens only, and the LM head is applied only at those positions so training fits on an ~8 GB GPU.
- Samples whose gold trajectory contains `sys.ask_missing_info` are duplicated once; the validation split is by sample id; the adapter with the best validation loss is kept.

## Results

Held-out evaluation uses 154 training samples that were excluded from both ASR and LLM training (`make_val_ids.py`). *Sequence accuracy* is our own proxy, not the official metric: the full call sequence must match the gold one (same tools, same order); free-text arguments marked `x-match: fuzzy` count as equal when token-F1 ≥ 0.7, all other arguments must match exactly.

| | Baseline | Final |
|---|---|---|
| Held-out WER (ASR) | ≈ 27% (PhoWhisper-medium, no fine-tuning) | 8.6% |
| Sequence accuracy, gold transcripts | 34.4% (before history fix) | 47.4% |
| Sequence accuracy, ASR transcripts | 32.5% (before history fix) | 36.4% |
| Public leaderboard | 5.5 | 34.39 |

Main findings from the error analysis (`score_train.py`, `show_errors.py`, `compare_modes.py`):
- Dropping earlier tool results from the history caused many wrong-ID errors; restoring them was the largest single gain.
- Of the 21 samples that are correct with gold transcripts but wrong with ASR transcripts, 17 are caused by recognition errors in the current turn (names, quantities, verbs such as "xoá" → "xá").
- Remaining LLM errors: deciding when to ask for missing information, choosing an item from a result list under a condition (cheapest, balance check), and time arithmetic for scheduling.
- Adding ASR-style noise to the training transcripts (`decode_train_asr.py`, `build_sft_data.py --asr-base`) did not give a measurable improvement in our runs.

## Repository layout

```
main.py                 inference (agent loop); also evaluation modes
src/
  asr_module.py         PhoWhisper pipeline wrapper
  asr_noise.py          ASR-style noise generator (optional augmentation)
  executor.py           thin wrapper around zaic_tools.ToolEnv
  fine_tune_asr.py      LoRA fine-tuning of the ASR model
  llm_agent.py          Qwen wrapper (4-bit/bf16, optional LoRA adapter, <tool_call> parsing)
  prompt_builder.py     tool filtering/rendering, system prompt, history conversion, text normalization
build_sft_data.py       builds multi-step SFT conversations from train.jsonl
train_llm_sft.py        QLoRA training of the agent
decode_train_asr.py     runs an ASR model over the training audio (for noise augmentation)
make_val_ids.py         ids that are held out from both ASR and LLM training
eval_asr.py             WER on the held-out samples
score_train.py          sequence / F1 metrics and error categories against gold
show_errors.py, show_tool.py, show_raw.py, compare_modes.py, dump_history.py
                        error-analysis helpers (write readable .txt files)
download_models.py      downloads the base models into ./models
Dockerfile, docker_test.sh, make_requirements.sh   container packaging
```

## Setup

```bash
pip install -r requirements.txt
python download_models.py          # PhoWhisper-medium (the Qwen2.5-3B-Instruct lines are commented out; enable them)
```

Expected data layout (competition data is not redistributed here):

```
data/
  train/          train.jsonl, audio/, train_tools_catalog.json, zaic_tools/, ...
  public_test/    public_test.jsonl, audio/, public_test_tools_catalog.json, zaic_tools/, ...
```

## Training

```bash
python -m src.fine_tune_asr        # -> models/PhoWhisper-medium-lora-merged
python build_sft_data.py           # -> data/sft_train.jsonl
python train_llm_sft.py            # -> models/qwen-sft-lora
python make_val_ids.py             # -> data/val_ids.txt
```

Configuration can be overridden with environment variables: `ZAIC_SFT_DATA`, `ZAIC_SFT_OUT`, `ZAIC_EPOCHS`.

## Inference

```bash
python main.py                     # public_test -> result/submission.jsonl
```

Useful environment variables: `ASR_MODEL_PATH`, `LLM_MODEL_PATH`, `LLM_ADAPTER` (empty string to disable the adapter), `ZAIC_LLM_4BIT` (`1`/`0`, default: automatic by GPU memory), `ZAIC_ASR_BEAMS` (beam size, default 1), `ZAIC_LIMIT` (process only the first N samples).

## Evaluation on held-out training samples

```bash
python main.py train valgold       # gold transcripts: upper bound of the LLM
python main.py train val           # ASR transcripts: realistic score
python score_train.py --dir result/train_valgold
python score_train.py --dir result/train_val
python eval_asr.py 100 ./models/PhoWhisper-medium-lora-merged
```

The helper scripts write their detailed output to text files so Vietnamese text can be inspected in an editor (some terminals drop combining diacritics).

## Docker

The container runs fully offline. The mounted split folder (default `/data`) must contain `<split>.jsonl`, `audio/`, the tools catalog and `zaic_tools/`; the result is written to `result/submission.jsonl`. Please adjust the files to the organisers' Docker guide if it differs.

```bash
bash make_requirements.sh          # pins library versions from the current environment
bash docker_test.sh                # build + run on 20 public_test samples with --network none
```

## Acknowledgements

[PhoWhisper](https://github.com/VinAIResearch/PhoWhisper) (VinAI Research) and [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Alibaba). Please check each model's licence before reuse.
