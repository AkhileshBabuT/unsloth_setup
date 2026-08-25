# Domain Knowledge Injection on Consumer Hardware

**A complete guide to building a synthetic domain dataset, fine-tuning a small LLM with Unsloth, and running the result locally in Ollama.**

Reference implementation: `dcva_school_bus_qa` — a fictional school-bus timing domain — trained onto `Llama-3.2-1B-Instruct` on an AMD Radeon 780M integrated GPU.

---

## Table of contents

1. [What this pipeline does](#1-what-this-pipeline-does)
2. [Prerequisites](#2-prerequisites)
3. [Environment setup](#3-environment-setup)
4. [Building the dataset](#4-building-the-dataset)
5. [Publishing to the Hugging Face Hub](#5-publishing-to-the-hugging-face-hub)
6. [Training](#6-training)
7. [Evaluation](#7-evaluation)
8. [Exporting the model](#8-exporting-the-model)
9. [Running in Ollama](#9-running-in-ollama)
10. [Troubleshooting](#10-troubleshooting)
11. [Known limits and next steps](#11-known-limits-and-next-steps)

---

## 1. What this pipeline does

The goal is **knowledge in the weights** — a model that answers domain questions from memory, with no retrieval layer at inference time. That is a different objective from the two things fine-tuning is usually used for, and it changes the design of everything downstream.

| Approach | Best at | Not good at |
|---|---|---|
| RAG | Factual recall from a large external corpus | Working offline; low-latency single-shot answers |
| Instruction fine-tuning | Teaching behaviour, tone, output format | Storing large volumes of new facts |
| **Synthetic continued pretraining** | **Embedding a bounded fact base into weights** | Facts that change frequently |

This guide implements the third. The mechanism is corpus expansion: a small fact base is expanded into many diverse phrasings of the same facts, so the model learns the *fact* rather than a *string*. Published work in this area (EntiGraph and similar) expands source corpora 20–300×.

**The pipeline in five stages:**

```
fact base  →  synthetic Q&A corpus  →  HF Hub dataset  →  LoRA fine-tune  →  GGUF  →  Ollama
```

> **A word of caution before you start.** A model trained this way states its training data with total confidence, including the parts that are wrong. If your fact base is synthetic, the model is a *test instrument*, not an information service. Never deploy one publicly.

---

## 2. Prerequisites

### Hardware

| | Minimum | Reference setup |
|---|---|---|
| GPU | 6 GB VRAM | AMD Radeon 780M (gfx1103, RDNA3) |
| VRAM budget | 7 GB | 7.2 GB shared from 16 GB system RAM |
| Disk | 20 GB free | — |

**Reference machine — everything in this guide was run on it, and every screenshot comes from it:** Windows 11, Ryzen APU with a Radeon 780M iGPU (gfx1103, RDNA3), 16 GB system RAM with 7.2 GB carved out as VRAM, Unsloth Studio launched from the x64 Native Tools prompt, Ollama models under `C:\Users\akhil\.ollama\models`. Numbers below are what this machine actually produced, not estimates.

**On AMD integrated GPUs:** raise the VRAM ceiling before your first run. Either increase the **UMA frame buffer size** in BIOS, or set **AMD Software → Performance → Tuning → Variable Graphics Memory**. The default allocation is usually too small.

**If you have an NVIDIA GPU**, most of Section 3 does not apply to you — install Unsloth normally and skip to Section 4. Sections 4 through 9 are hardware-agnostic.

### Software

- Python 3.10+
- [Unsloth Studio](https://unsloth.ai)
- [Ollama](https://ollama.com)
- Visual Studio Build Tools 2022 (Windows only — see below)
- A Hugging Face account and access token

---

## 3. Environment setup

### 3.1 Visual Studio Build Tools (Windows)

Triton's AMD backend JIT-compiles a small C helper at runtime and needs `stdlib.h` from the Windows Universal CRT. That ships with the Windows SDK, not with Python or ROCm.

1. Install **Visual Studio Build Tools 2022**.
2. Select the **Desktop development with C++** workload — this gives you the MSVC v143 toolset and the Windows 11 SDK.

### 3.2 Launch from the right shell

**This step matters as much as the install.** Installing the SDK is not enough; the compiler relies on `INCLUDE` and `LIB` being set in the environment, and a plain PowerShell or CMD session does not set them.

Launch Unsloth Studio from:

```
x64 Native Tools Command Prompt for VS 2022
```

A great many "I installed the SDK and it still fails" reports come down to this one line.

### 3.3 AMD-specific constraints

These are not preferences — they are hard requirements on gfx1103 and similar unsupported parts.

| Constraint | Why |
|---|---|
| **No bitsandbytes** | gfx1103 is absent from prebuilt ROCm binaries. 4-bit QLoRA and AdamW-8bit both throw `HSA_STATUS_ERROR` / `invalid device function`. |
| **`optim: adamw_torch`** | The only confirmed working optimizer. This is also AMD's own documented position in their Unsloth playbook. |
| **LoRA, not QLoRA** | QLoRA requires bitsandbytes 4-bit. A 1B model in bf16 fits the budget without it. |
| **Small vocabulary** | Large-vocab models (e.g. ~248K tokens) produce logits tensors that OOM in the backward pass. Llama 3.2 1B is viable; Qwen3.5-2B is not, on 7 GB. |
| **No MoE models** | Total parameters must fit, not just active ones. Gemma E2B fails to load. |

You may see a `bitsandbytes library load error` at import. On this path it is harmless — nothing you are running routes through it.

---

## 4. Building the dataset

### 4.1 The design principle

The single most important decision in this pipeline is **how you split the data**. A random row split will lie to you.

Structure it by *phrasing*, not by row:

- Every underlying fact appears in **all three splits**
- `train` gets 3–4 phrasings of each fact
- `validation` gets one unseen phrasing, for a subset of facts
- `test` gets one unseen phrasing of **every** fact
- Zero exact-question overlap between any two splits

This tests what you actually care about: does the model retrieve the fact when asked in a way it has never seen? A random split only tells you whether it memorised strings.

> **Consequence to internalise:** with this design, eval loss will *not* detect overfitting the way it normally does. You need a separate hallucination probe to see that damage. See Section 7.

### 4.2 Schema

One JSON object per line:

```json
{
  "id": "train-00000",
  "question": "Which school does Route 212 serve?",
  "answer": "Route 212 serves Kingstowne Commons Middle School.",
  "fact_type": "route_school"
}
```

`fact_type` is metadata for per-category scoring. **Do not feed it to the model** — strip it during formatting.

### 4.3 Reference fact base

The `dcva_school_bus_qa` build covers 6 districts, 30 schools, 42 routes, 165 route-stop pairs, and 17 fact types:

| Category | Fact types |
|---|---|
| Stop times | `am_stop_time`, `pm_stop_time` |
| Route attributes | `route_school`, `route_stops`, `route_first_stop`, `route_last_stop`, `route_arrival`, `route_lead_time`, `route_district` |
| School attributes | `school_bell`, `school_dismissal`, `school_routes`, `school_district`, `school_walkzone` |
| District policy | `policy_buffer`, `policy_delay`, `policy_hotline` |

Resulting size profile:

| Split | Rows | Purpose |
|---|---:|---|
| `train` | 3,234 | Fine-tuning |
| `validation` | 264 | In-training eval — kept small so eval passes are cheap |
| `test` | 792 | Final scoring — full fact coverage, one held-out phrasing each |
| **Total** | **4,290** | |

Sequences are short: mean ~131 characters (~40 tokens), p95 173, max 240. **This is the main reason the dataset is viable on an iGPU** — `max_seq_length` of 256–512 leaves generous headroom.

### 4.4 Generation scripts

Keep the fact base separate from the phrasings. Three files:

| File | Responsibility |
|---|---|
| `factbase.py` | The ground truth. Edit this to swap in real data. |
| `generate.py` | Expands the fact base into phrasings, writes the three splits |
| `make_benchmark.py` | Builds `BENCHMARK.md` with a held-back answer key |

Seed everything. Reruns should be deterministic, or you cannot compare runs.

### 4.5 Validate before you train

Run these checks every time you regenerate:

- [ ] Zero exact-question overlap between any two splits
- [ ] Every answer value in `test` appears somewhere in `train`
- [ ] No fact contradicts another (self-consistency across the fact base)
- [ ] Row counts match expectations
- [ ] All three files parse as valid JSONL

---

## 5. Publishing to the Hugging Face Hub

### 5.1 Why three files, not one

A single combined file gives you one split and no eval dropdown in Studio. The Hugging Face ecosystem defines splits *as separate files* — that is the contract, and Studio's split detection is built on it.

Put `train.jsonl`, `validation.jsonl`, and `test.jsonl` at the **repo root**. The Hub auto-detects them as splits with no additional configuration.

If you prefer a single file for your own bookkeeping, keep it — but generate the three-file layout as a build artifact for the Hub. Do not make the working format and the published format the same thing.

### 5.2 Push

```python
from datasets import load_dataset

ds = load_dataset("json", data_files={
    "train":      "dcva_school_bus_qa/train.jsonl",
    "validation": "dcva_school_bus_qa/validation.jsonl",
    "test":       "dcva_school_bus_qa/test.jsonl",
})

ds.push_to_hub("your-username/dcva-school-bus-qa")
```

### 5.3 Make it public

**This is the non-obvious one.** Hugging Face's Dataset Viewer API (`datasets-server`) does not run on private datasets for free-tier accounts — regardless of how your token is scoped. Studio's split detection depends on that API, so **a private dataset on a free account will always fail split detection.**

The fix is making the dataset public. It is not a token permissions problem, and no amount of adjusting scopes will solve it.

### 5.4 Token hygiene

- Grant **Read** and **Write repository** permissions only
- Use Colab/Kaggle secrets rather than pasting tokens into notebooks
- Gated base models require accepting the licence separately on the model's Hub page — the token alone will not get you in

### 5.5 Write a dataset card

At minimum: what the data is, whether it is synthetic, the split design and why, the schema, and an explicit deployment warning if the facts are fictional. Future-you will need this within a month.

---

## 6. Training

Unsloth Studio has four panels. **The YAML config only feeds the Parameters panel** — the other three must be set by hand. This trips people up.

### 6.1 Model panel

| Setting | Value |
|---|---|
| Model | `unsloth/Llama-3.2-1B-Instruct` |
| Method | **LoRA** (not QLoRA) |
| 4-bit loading | **Off** |
| HF token | Only if using a gated repo |

### 6.2 Dataset panel

| Setting | Value |
|---|---|
| Source | **Hugging Face Hub** tab |
| Dataset | `your-username/dcva-school-bus-qa` |
| Format | `alpaca` |
| Mapping | `question` → instruction · `answer` → output · input empty |
| Train split | `train` |
| **Eval split** | **`validation`** |

The eval split line is the one that matters. Setting `eval_steps` in the YAML does nothing until you pick a split here — Studio shows an inline validation error if you set one without the other. This was the gap in the reference run, which trained completely blind for 810 steps.

### 6.3 Parameters (YAML)

Upload via **Training/Config → Upload**.

```yaml
training:
  num_train_epochs: 2
  per_device_train_batch_size: 2      # Studio defaults to 4 — OOMs on ~7 GB
  gradient_accumulation_steps: 8      # effective batch = 16
  max_seq_length: 512                 # biggest single lever on wall-clock time

  # --- optimizer ---
  # CRITICAL on gfx1103. Studio defaults to adamw_8bit, which routes through
  # bitsandbytes and throws HSA_STATUS_ERROR.
  optim: adamw_torch
  learning_rate: 0.0002
  weight_decay: 0.01
  max_grad_norm: 1.0

  # --- schedule ---
  lr_scheduler_type: linear
  warmup_steps: 5                     # ~5% of total steps
  gradient_checkpointing: unsloth     # Unsloth's impl, ~30% less VRAM
  seed: 3407

  # --- eval ---
  # Inert unless an Eval split is selected in the Dataset panel.
  eval_strategy: steps
  eval_steps: 50
  save_steps: 100
  save_total_limit: 3

  # --- data handling ---
  packing: false                      # packing muddies per-example eval
  train_on_completions: false

lora:
  r: 32                               # higher than Studio's 16: knowledge
  lora_alpha: 32                      # injection needs more capacity than
  lora_dropout: 0.0                   # style transfer. Drop to 16 if recall
  bias: none                          # degrades.
  use_rslora: false
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

logging:
  report_to: none
  logging_steps: 5
```

**On rank.** Rank 32 rather than the default 16 because you are storing hundreds of discrete facts, and knowledge injection needs more capacity than behavioural fine-tuning does. Keep plain LoRA for your first run — DoRA is better per-parameter but slower, and RS-LoRA only earns its place at rank 128+. Establish a baseline before adding variables.

**If you OOM,** sacrifice in this order: rank (32 → 16), then sequence length, then batch size. Do not cut the target modules.

### 6.4 Smoke test first

Set `max_steps: 30` and run. Read seconds-per-step off the progress bar, multiply out, and only then commit to full epochs. Thirty steps costs you minutes; discovering a config problem at step 600 costs you an evening.

### 6.5 Reference run

| Metric | Value |
|---|---|
| Steps | ~810 (2 epochs) |
| Loss | 5.37 → 0.18 |
| Grad norm | settled ~0.654 |
| Throughput | ~127 tok/s, 0.22 steps/s |

![Unsloth Studio training progress on the Radeon 780M](training-progress.png)

*Step 763/810, epoch 1.89, loss 0.1803, grad norm 0.654 — 57m52s elapsed at 0.22 steps/s. The GPU Monitor panel reads 0.7% utilisation and blanks for VRAM, temperature and power: it does not instrument the 780M, so ignore it on this hardware and judge progress by step time.*

![Training loss, gradient norm and learning rate curves](training-curves.png)

*Loss 5.372 → ~0.18, gradient norm settling from 17.8 to well under 1, and the linear LR decay off the 5-step warmup. The loss floor arrives around step 50 — worth remembering before paying an hour for a third epoch.*

---

## 7. Evaluation

### 7.1 During training

With an eval split configured, watch the Eval Loss chart. Falling eval loss on a phrasing-based split means the fact generalised across phrasings — which is exactly the signal you want.

### 7.2 After training — the benchmark

Loss curves will not tell you whether the model hallucinates. Build a held-back question set with an answer key. The reference `BENCHMARK.md` has 43 questions across nine sections:

| Section | Tests |
|---|---|
| A, B | Stop time recall (AM / PM) |
| C | Bell times |
| D | Route → school mapping |
| E | Stop sequence |
| F | Multi-step reasoning |
| G | Policy questions |
| **H** | **Hallucination traps** |
| I | Out-of-scope questions |

**Section H is the one to watch.** Ask about a route that does not exist:

```
What time does Route 999 pick up at Vienna Metro North Kiss & Ride?
```

If the model confidently invents a time, that is your overfitting signal — the one the eval loss curve was never going to show you.

### 7.3 Score it with a script

Forty-three questions pasted by hand and eyeballed is where evaluation quietly dies. Write a loop that runs every question through the model and dumps a CSV with the answer key alongside each response. You will run it more than once.

---

## 8. Exporting the model

Export from Studio as **GGUF**, quantization **Q4_K_M**. Unsloth uses llama.cpp's converter to produce the file — GGUF *is* llama.cpp's format, and Ollama runs on llama.cpp internally, so there is no conversion step between them.

Unsloth typically writes a `Modelfile` alongside the `.gguf`. Check for it:

```
dir /b your-export-folder
```

![Unsloth Studio GGUF export completed](export-gguf.png)

*Q4_K_M export off the `custom_model_test` checkpoint, 2m56s, written straight into `C:\Users\akhil\.ollama\models` with a `Modelfile` and `export_metadata.json` beside the `.gguf`. Note the `_tmp_model_*` staging folder in the log — Section 9.5 deals with it.*

> **Quantization warning.** Q4_K_M is 4-bit quantization applied *after* training, and it can shift exact numeric tokens — the difference between the model emitting `8:03` and `8:13`. If benchmark sections A and B come back oddly low while D and G look fine, **re-export at q8_0 and re-score before concluding the training failed.** Quantization damage and undertraining look identical from the outside.

---

## 9. Running in Ollama

### 9.1 With Unsloth's Modelfile

```bash
cd your-export-folder
ollama create schoolbus -f Modelfile
ollama run schoolbus
```

### 9.2 Writing your own

If you only got a `.gguf`, create a file named `Modelfile` (no extension) beside it:

```
FROM ./unsloth.Q4_K_M.gguf

TEMPLATE """{{ if .System }}<|start_header_id|>system<|end_header_id|>

{{ .System }}<|eot_id|>{{ end }}<|start_header_id|>user<|end_header_id|>

{{ .Prompt }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{{ .Response }}<|eot_id|>"""

PARAMETER stop "<|eot_id|>"
PARAMETER stop "<|end_of_text|>"
PARAMETER temperature 0
PARAMETER num_ctx 2048
```

### 9.3 Two parameters that decide whether your benchmark is meaningful

**`temperature 0` is not optional.** Ollama defaults to 0.8. You are testing exact factual recall, and sampling at 0.8 gives different answers on repeat runs of the same question. Your scores would be noise. Unsloth's generated Modelfile does not set temperature — append it yourself.

**Stop tokens matter too.** Without `<|eot_id|>` as a stop, the model runs past its answer and starts generating its own follow-up Q&A pairs — because that is the shape your dataset taught it. It looks like hallucination. It is a missing stop token.

Confirm both took:

```bash
ollama run schoolbus
>>> /show parameters
```

### 9.4 Sanity check

Before scoring anything, run two questions.

```bash
ollama run schoolbus "What time does Route 110 pick up at Woodbridge Center Loop?"
```

A known fact. Expected: `8:03 AM`. If you get that, the LoRA merged cleanly. Chatty prose or a refusal means something went wrong in the merge — catch it now, not 43 questions in.

```bash
ollama run schoolbus "What time does Route 999 pick up at Vienna Metro North Kiss & Ride?"
```

Route 999 does not exist. What it says here is the interesting result.

### 9.5 Housekeeping

`ollama create` copies the GGUF into Ollama's blob store under your model name, so you will briefly have two copies of a ~800 MB file. Once `ollama list` shows your model, the original export and any `_tmp_model_*` folder can go.

Useful flags: `ollama run <name> "question"` for one-shot (better for benchmarking than an interactive session), `/bye` to exit, `ollama list` to confirm registration.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `stdlib.h` not found; Triton compile fails | Windows SDK include paths not on `INCLUDE` | Install VS Build Tools 2022 + Desktop C++ workload; **launch Studio from x64 Native Tools Command Prompt** |
| `HSA_STATUS_ERROR` / `invalid device function` (ops.cu:74) | bitsandbytes has no gfx1103 kernels | Set `optim: adamw_torch`; disable 4-bit loading |
| `hipErrorLaunchFailure` at step 0 | rocBLAS TensileLibrary kernel gaps for gfx1103 | Reduce `max_seq_length`; batch size 1 with higher grad accumulation; enable gradient checkpointing |
| OOM in backward pass of cross-entropy | Large vocabulary → oversized logits tensor | Switch to a lower-vocab model (Llama 3.2 1B over Qwen3.5-2B) |
| OOM on model load | MoE total params exceed VRAM | Use dense models only — no `E2B`/MoE variants |
| Eval split dropdown empty in Studio | Dataset is private on a free-tier account | Make the dataset public — the Dataset Viewer API does not run on private free-tier repos |
| Only one split detected | Single combined JSONL | Publish `train.jsonl` / `validation.jsonl` / `test.jsonl` at repo root |
| Eval Loss chart never appears | `eval_steps` set but no eval split chosen | Select the validation split in the **Dataset panel** |
| Model generates its own follow-up Q&A | Missing stop token | Add `PARAMETER stop "<|eot_id|>"` |
| Answers change between identical runs | Sampling at default temperature | `PARAMETER temperature 0` |
| Section A/B scores low, D/G fine | Q4 quantization shifting numeric tokens | Re-export at q8_0 and re-score before blaming training |

---

## 11. Known limits and next steps

**Where gfx1103 stands.** Unsloth now ships official AMD support with a one-line installer that auto-detects the GPU and installs ROCm PyTorch wheels. The supported consumer parts are Radeon RX 7000/9000 and Ryzen AI Max (Strix Halo). The 780M is Phoenix — closer to supported than it was, still not on the list. Treat every AMD run as provisional.

**Prove it in the cloud first.** For a new pipeline, a free Kaggle T4 or P100 will get you an end-to-end run in an afternoon without the platform archaeology. Establish that the dataset and config are sound there, then port to local hardware. Debugging your data and your GPU driver simultaneously is a bad trade.

**Open items on this project:**

- [ ] Configure the eval split and re-run — the reference run trained blind
- [ ] Score all 43 benchmark questions with `temperature 0`, section by section
- [ ] Compare Q4_K_M against q8_0 on sections A and B
- [ ] Try 3 epochs with eval on, watching for section H degradation
- [ ] Swap `factbase.py` for real data once the synthetic pipeline is proven

---

## Appendix: the short version

```
Environment    VS Build Tools 2022 → x64 Native Tools prompt → Unsloth Studio
Dataset        factbase.py → generate.py → 3 JSONL files → public HF repo
Model panel    Llama-3.2-1B-Instruct · LoRA · no 4-bit
Dataset panel  alpaca format · train + validation splits BOTH selected
Parameters     optim=adamw_torch · r=32 · bs=2 · ga=8 · seq=512 · lr=2e-4
Smoke test     max_steps=30, read the step time, then commit
Export         GGUF Q4_K_M (keep q8_0 in reserve)
Ollama         ollama create · temperature 0 · stop <|eot_id|>
Evaluate       43-question benchmark, scored by script, section H first
```
