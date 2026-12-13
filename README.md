<div align="center">

<img src="docs/img/banner.png" alt="Tez: Hindi and Hinglish sentiment, 5 to 8 times faster on a CPU" width="100%">

# Tez (तेज़): fast Hindi + Hinglish sentiment on a CPU

**Fine-tune a large Indian-language transformer, distil it into a small one, export to ONNX, quantise to INT8, and measure every step on the same machine.**

[![Live demo](https://img.shields.io/badge/live_demo-open-f2a900?style=for-the-badge)](https://tez-3t8r.onrender.com)
[![CI](https://img.shields.io/github/actions/workflow/status/amannraj0/Tez/ci.yml?branch=main&label=CI&style=for-the-badge)](https://github.com/amannraj0/Tez/actions/workflows/ci.yml)
[![Pipeline](https://img.shields.io/github/actions/workflow/status/amannraj0/Tez/pipeline.yml?branch=main&label=train%20%2B%20benchmark&style=for-the-badge)](https://github.com/amannraj0/Tez/actions/workflows/pipeline.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-16143a?style=for-the-badge)](LICENSE)

[**Live demo**](https://tez-3t8r.onrender.com) · [API docs](https://tez-3t8r.onrender.com/docs) · [Explained from zero](docs/EXPLAINED.md) · [All results (JSON)](results/summary.json)

</div>

---

## 🔎 Overview

People in India write online the way they speak: Hindi and English mixed in one sentence, usually typed in English letters (*"yaar ye movie toh ekdum mast thi"*).
Tez labels such a message **negative, neutral or positive**. It does this on an ordinary CPU, with no GPU.

The project has two parts:

1. **Accuracy.** [MuRIL](https://huggingface.co/google/muril-base-cased), Google's BERT for 17 Indian languages, is fine-tuned on ~14k Hinglish tweets and Hindi reviews.
   This is the **teacher**, and it reaches a test macro-F1 of **0.708**.
2. **Speed.** The teacher is turned into a model that is **5.1× faster on one CPU thread (7.69× on 4 threads) and 9× smaller**.
   It reaches a macro-F1 of **0.697**, 1.1 points below the teacher. Three steps get there, and each one is benchmarked:
   - distillation into a 6-layer student with a trimmed vocabulary
   - export to ONNX Runtime
   - INT8 quantisation

The finished model is served by a FastAPI service with dynamic micro-batching, Prometheus metrics and a website. Everything runs from one button on free GitHub Actions CPUs, from downloading the data to committing the production model.

<div align="center"><img src="docs/img/demo.gif" alt="The live demo classifying Hindi and Hinglish sentences and highlighting which words mattered" width="92%"></div>

## 📊 Results at a glance

<img src="docs/img/staircase.png" alt="Latency per sentence for each optimisation step" width="100%">

| Step | Test macro-F1 | Size | p50, 1 thread | p99, 1 thread | p50, 4 threads | Faster than the teacher |
|---|---:|---:|---:|---:|---:|---:|
| 1. Teacher (MuRIL-base, PyTorch FP32) | 0.708 | 950 MB | 61 ms | 84 ms | 41 ms | **1.0×** (4 threads: 1.0×) |
| 2. Distil → 6-layer student | 0.699 | 244 MB | 30 ms | 42 ms | 21 ms | **2.0×** (4 threads: 2.0×) |
| 3. Export to ONNX Runtime (fused) | 0.699 | 244 MB | 24 ms | 36 ms | 10 ms | **2.6×** (4 threads: 4.0×) |
| 4. INT8 (FFN outputs kept FP32) | 0.697 | 104 MB | 12 ms | 19 ms | 5.4 ms | **5.1×** (4 threads: 7.7×) |

*Measured in one process on one machine (Intel(R) Xeon(R) 6975P-C, 4 vCPU GitHub Actions runner, ONNX Runtime 1.32.0, PyTorch 2.15.0+cpu). Each variant gets 30 warm-up calls, then 300 single-sentence requests drawn from the real test set. Tokenisation is included in every timing.*

**Production rule** (written down before looking at results): *fastest student whose INT8 macro-F1 is within 0.02 of the teacher*. It selected **student-l6-onnx-int8**.

## 🧭 Contents

1. [How it is built](#-how-it-is-built)
2. [Data](#1-data)
3. [The teacher: full fine-tune vs LoRA](#2-the-teacher-full-fine-tune-vs-lora)
4. [Distillation: a small student](#3-distillation-a-small-student)
5. [ONNX and INT8, and the INT8 trap](#4-onnx-and-int8-and-the-int8-trap)
6. [Full benchmark](#5-full-benchmark)
7. [Serving and load test](#6-serving-and-load-test)
8. [Error analysis](#7-error-analysis)
9. [Stretch goal: a 0.5B LLM with LoRA](#8-stretch-goal-a-05b-llm-with-lora)
10. [Run it yourself](#%EF%B8%8F-run-it-yourself)
11. [Repository map](#-repository-map)
12. [Design decisions and limitations](#-design-decisions-and-limitations)
13. [For interviewers](#-for-interviewers)

## 🏗 How it is built

<img src="docs/img/pipeline.png" alt="Pipeline: data, teacher, students, optimise and benchmark on GitHub Actions; release; live service" width="100%">

```mermaid
flowchart LR
    D[SentiMix + IndicSentiment<br/>clean, dedupe, split] --> T[Teacher<br/>MuRIL fine-tune]
    D --> TL[Teacher with LoRA]
    D --> Q[Qwen2.5-0.5B + LoRA]
    T -->|soft labels| S2[Student 2L] & S4[Student 4L] & S6[Student 6L]
    D --> S4n[Student 4L, labels only]
    S2 & S4 & S6 & S4n --> O[ONNX export, graph fusion,<br/>INT8, benchmark, error analysis]
    T --> O
    O -->|rule picks one| M[(models/serving<br/>model.int8.onnx)]
    M --> API[FastAPI + micro-batching<br/>Docker on Render]
```

The whole pipeline is [`.github/workflows/pipeline.yml`](https://github.com/amannraj0/Tez/blob/main/.github/workflows/pipeline.yml). It runs on GitHub's free 4-vCPU machines with no GPU.

- The teacher, the LoRA teacher and the LLM train in parallel jobs.
- The four students then train in parallel.
- One final job exports, quantises and benchmarks every variant on a single machine. It picks the production model and commits `results/` and `models/serving/` back to the repo.

## 1. Data

| Dataset | Content | Rows used | Licence |
|---|---|---:|---|
| [SemEval-2020 Task 9 SentiMix](https://zenodo.org/records/3974927) (Patwa et al., 2020) | Hinglish tweets, 3 labels | 19,705 | CC BY 4.0 |
| [AI4Bharat IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment), Hindi (Doddapaneni et al., 2023) | Product reviews in Devanagari | 1,152 | CC0 1.0 |

I checked both licences before use; details are in [`data/README.md`](data/README.md).
[`src/tez/data.py`](src/tez/data.py) handles the preparation:

- downloads the files and verifies the archive's MD5
- repairs the tweets' mojibake (`ðŸ˜…` → 😅) with `ftfy`
- normalises links and `@mentions`
- removes duplicates
- splits the data **train 14,657 / validation 3,104 / test 3,096**

SentiMix keeps its official test split. IndicSentiment is split 70/15/15, stratified by label.
Every row also records its script and a [code-mixing index](https://aclanthology.org/W16-5801/) (CMI), which the error analysis uses.

The test set is used **only** for final scores. Every choice (epochs, quantisation settings) is made on validation.

## 2. The teacher: full fine-tune vs LoRA

| Teacher | Trained weights | CPU training time | Test macro-F1 |
|---|---:|---:|---:|
| MuRIL-base, full fine-tune (word embeddings frozen) | 86.0M (36%) | 55 min | **0.708** |
| MuRIL-base + LoRA (PEFT, r=16, query/value) | 0.59M (0.2%) | 56 min | 0.674 |

Both teachers used 3 epochs, batch 32, max length 128, and length-bucketed batches (similar-length sentences together, so there is less padding).

LoRA trains **145× fewer weights** and loses 3.4 points. It took about as long on CPU, because the forward and backward passes through the frozen 237M-parameter network still dominate.
LoRA's advantage is storage and multi-tenant serving, not CPU training time.
The full fine-tune is the teacher. Its frozen 197k-row embedding table cuts trainable weights by 64% with no measurable loss.

## 3. Distillation: a small student

<img src="docs/img/distill.png" alt="How the student is made: fewer layers, a smaller vocabulary, and learning from the teacher's probabilities" width="100%">

[`src/tez/distill.py`](src/tez/distill.py) builds the student in three steps:

- **Fewer layers.** The student is initialised by copying evenly spaced teacher layers. Six layers means teacher layers 0, 2, 4, 7, 9 and 11, so the student starts with useful knowledge.
- **Smaller vocabulary.** MuRIL's 197,285-piece vocabulary covers 17 languages and makes up most of its size. Tez keeps only the pieces that appear in train and validation, plus every single-character piece, so any unseen word can still be spelled out.
  That leaves **22,862** pieces. 74% of test sentences tokenise exactly as before; the rest fall back to smaller pieces.
- **Knowledge distillation.** The loss is `0.3 · cross-entropy(labels) + 0.7 · T² · KL(teacher ‖ student)` at temperature T = 2.
  The teacher's probabilities ("70% neutral, 25% positive") carry more information than the hard label.

| Model | Layers | Parameters | Test macro-F1 | CPU training time |
|---|---:|---:|---:|---:|
| Teacher, full fine-tune | 12 | 238M | 0.708 | 55 min |
| Student, 2 layers | 2 | 33M | 0.684 | 16 min |
| Student, 4 layers | 4 | 47M | 0.686 | 33 min |
| Student, 4 layers, labels only (no teacher) | 4 | 47M | 0.675 | 28 min |
| Student, 6 layers **← production** | 6 | 61M | 0.699 | 56 min |

**The ablation shows distillation is worth it.** The same 4-layer student trained on labels alone scores 1.1 points lower.

## 4. ONNX and INT8, and the INT8 trap

[`src/tez/export.py`](src/tez/export.py) builds the fast versions in three steps:

1. Export with `torch.onnx.export` (opset 17).
2. Run ONNX Runtime's transformer optimiser, which fuses Attention, SkipLayerNorm, BiasGelu and EmbedLayerNorm into single kernels.
3. Apply dynamic INT8 quantisation.

<img src="docs/img/quant.png" alt="Plain INT8 loses 4 to 7 macro-F1 points; keeping feed-forward outputs in FP32 recovers it" width="100%">

**Quantising every layer cost 4 to 7 macro-F1 points.** The study in [`src/tez/quant_study.py`](src/tez/quant_study.py) tried 8 settings on the **validation** set (3,104 sentences).
It found that the damage comes from the **feed-forward output projection** of each layer. Those activations contain a few very large outliers, so one shared 8-bit scale loses the resolution that ordinary values need (the effect is described in [LLM.int8()](https://arxiv.org/abs/2208.07339)).
Keeping just those 6 matrices in FP32, and using 7-bit per-channel weights, recovers almost all of the accuracy.

| Setting | Validation macro-F1, 6 layers | p50, 1 thread | Validation macro-F1, 4 layers |
|---|---:|---:|---:|
| No quantisation (FP32) | 0.637 | 21 ms | 0.630 |
| INT8 everything (per-channel) | 0.611 | 6.1 ms | 0.579 |
| INT8, embeddings kept FP32 | 0.616 | 6.1 ms | 0.596 |
| INT8 7-bit, embeddings FP32 | 0.612 | 6.0 ms | 0.594 |
| INT8 7-bit everything | 0.611 | 6.2 ms | 0.575 |
| Unsigned INT8 weights | 0.588 | 19 ms | 0.541 |
| INT8 plain MatMuls only | 0.617 | 8.9 ms | 0.595 |
| **INT8 7-bit, FFN outputs FP32 (chosen)** | 0.634 | 10 ms | 0.622 |

The confirmation on **test**:

| | 6-layer student | 4-layer student | Teacher |
|---|---:|---:|---:|
| FP32 | 0.699 | 0.686 | 0.708 |
| INT8 every layer | 0.656 | 0.612 | 0.648 |
| INT8, FFN outputs FP32 | **0.697** | **0.688** | **0.705** |

PyTorch's own dynamic INT8 (`torch.ao.quantization.quantize_dynamic`) loses even more: 0.524 for the 6-layer student. That is why the service uses ONNX Runtime.

**The trade-off.** The mixed model is about 2× slower than "INT8 everything", but it is 4 points more accurate.
The 4-layer mixed model (0.688, 7.2 ms, **8.6× faster**) misses the 0.02 rule by 0.001. It is the right choice when latency matters more.

**Batch consistency.** Dynamic INT8 computes activation scales per batch, so a sentence's probabilities can shift slightly depending on its batch-mates.
The benchmark measures this: across 300 sentences scored alone and in a batch of 64, the label stays the same for 97%, and the largest probability change is 0.075.

## 5. Full benchmark

The benchmark code is [`src/tez/benchmark.py`](src/tez/benchmark.py), and the raw numbers are in [`results/benchmark.json`](results/benchmark.json).
It follows these rules:

- Every variant runs in the same process on the same machine.
- Each variant gets 30 warm-up calls, then 300 real test sentences.
- Requests are sent one at a time, the way an API receives them.
- Latency is reported as p50, p95 and p99, with 1 thread and with 4 threads.
- Throughput is measured at batch 32.
- Size is measured on disk.
- Quality is measured on the full test set.

| Variant | Test macro-F1 | Size | p50 / p95 / p99, 1 thread | p50, 4 threads | Speed-up (1 thread) | Sentences/s (batch 32, 4 threads) |
|---|---:|---:|---|---:|---:|---:|
| MuRIL teacher, PyTorch FP32 | 0.708 | 950 MB | 61 ms / 74 ms / 84 ms | 41 ms | 1.0× | 43 |
| Teacher, ONNX Runtime FP32 (fused) | 0.708 | 950 MB | 49 ms / 61 ms / 73 ms | 22 ms | 1.2× | 40 |
| Teacher, ONNX INT8 (every layer) | 0.648 | 238 MB | 12 ms / 16 ms / 19 ms | 6.7 ms | 5.1× | 147 |
| Teacher, ONNX INT8 (FFN outputs FP32) | 0.705 | 323 MB | 25 ms / 31 ms / 37 ms | 12 ms | 2.5× | 74 |
| Student L2, PyTorch FP32 | 0.684 | 131 MB | 9.5 ms / 12 ms / 14 ms | 7.1 ms | 6.5× | 251 |
| Student L4, PyTorch FP32 | 0.686 | 188 MB | 20 ms / 24 ms / 29 ms | 14 ms | 3.1× | 128 |
| Student L4 (labels only, no distillation), PyTorch FP32 | 0.675 | 188 MB | 19 ms / 24 ms / 27 ms | 14 ms | 3.2× | 129 |
| Student L6, PyTorch FP32 | 0.699 | 244 MB | 30 ms / 37 ms / 42 ms | 21 ms | 2.0× | 87 |
| Student L4, PyTorch dynamic INT8 | 0.595 | 101 MB | 6.1 ms / 7.9 ms / 9.4 ms | 4.7 ms | 10.1× | 306 |
| Student L4, ONNX Runtime FP32 (fused) | 0.686 | 188 MB | 16 ms / 20 ms / 24 ms | 6.6 ms | 3.9× | 121 |
| Student L4, ONNX INT8 (every layer) | 0.612 | 47.2 MB | 3.7 ms / 5.1 ms / 6.2 ms | 2.1 ms | 16.6× | 427 |
| Student L4, ONNX INT8 (FFN outputs FP32) | 0.688 | 75.5 MB | 7.2 ms / 9.4 ms / 12 ms | 3.6 ms | 8.6× | 218 |
| Student L6, PyTorch dynamic INT8 | 0.524 | 115 MB | 9.5 ms / 12 ms / 15 ms | 6.8 ms | 6.5× | 209 |
| Student L6, ONNX Runtime FP32 (fused) | 0.699 | 244 MB | 24 ms / 30 ms / 36 ms | 10 ms | 2.6× | 80 |
| Student L6, ONNX INT8 (every layer) | 0.656 | 61.5 MB | 5.4 ms / 7.5 ms / 9.1 ms | 3.1 ms | 11.3× | 304 |
| Student L6, ONNX INT8 (FFN outputs FP32) **← production** | 0.697 | 104 MB | 12 ms / 16 ms / 19 ms | 5.4 ms | 5.1× | 148 |

## 6. Serving and load test

The API lives in [`src/tez/serving/`](src/tez/serving). The production image contains ONNX Runtime, the Rust `tokenizers` library and FastAPI, and **no PyTorch**.

| Endpoint | Purpose |
|---|---|
| `POST /v1/classify` | `{"text": "..."}` → label, three scores, latency, batch size |
| `POST /v1/classify/batch` | up to 64 texts in one call |
| `POST /v1/explain` | which words drove the prediction (leave each word out, measure the change) |
| `GET /healthz`, `/readyz` | liveness, readiness (model loaded and warmed up) |
| `GET /metrics` | Prometheus: request latency histogram, batch sizes, model time |
| `GET /docs` | OpenAPI docs |

```bash
curl -s https://tez-3t8r.onrender.com/v1/classify -H 'content-type: application/json' -d '{"text":"yaar ye movie toh ekdum mast thi"}'
```

**Dynamic micro-batching** ([`batcher.py`](src/tez/serving/batcher.py)) works like this:

- Requests wait in a queue.
- The worker takes everything already waiting, then waits up to 4 ms for more, up to 32 requests.
- Inside a batch, sentences are sorted by length and run in chunks of 8. Without this, one long tweet would pad 31 short ones; sorting raised batch throughput from 93 to 161 sentences/s on 2 cores.

| Mode | Requests/s | p50 | p95 | p99 | Failures | Avg. batch |
|---|---:|---:|---:|---:|---:|---:|
| One request per model call (`TEZ_MAX_BATCH=1`) | 143 | 440 ms | 530 ms | 630 ms | 0 | 1.0 |
| Dynamic batching (`TEZ_MAX_BATCH=32`) | 166 | 360 ms | 520 ms | 580 ms | 0 | 31.92 |

Locust, 64 simulated users sending requests back to back for 60 s against the Docker image limited to 2 CPUs (GitHub Actions). Batching raises throughput **1.16×** and lowers p50 from 440 to 360 ms on the same 2 CPUs. (With 64 users hammering 2 CPUs, both modes are saturated, so the latencies are mostly queueing time. The single-request latency is in the benchmark above.) The first version of the batcher padded every batch to its longest tweet and was *slower* than no batching (0.71×); sorting by length inside the batch fixed it.

## 7. Error analysis

[`src/tez/errors.py`](src/tez/errors.py) splits the test set along the dimensions that make Indian social-media text hard. The output is [`results/errors.json`](results/errors.json).

| Slice | Sentences | Student (INT8) macro-F1 | Teacher macro-F1 |
|---|---:|---:|---:|
| code-mixing: heavy mixing (40+) | 664 | 0.679 | 0.698 |
| code-mixing: low mixing (CMI < 20) | 596 | 0.651 | 0.674 |
| code-mixing: medium mixing (20-40) | 1,662 | 0.699 | 0.699 |
| emoji: no | 2,512 | 0.692 | 0.710 |
| emoji: yes | 584 | 0.702 | 0.679 |
| length: long (> 25) | 323 | 0.714 | 0.739 |
| length: medium (12-25) | 2,450 | 0.691 | 0.699 |
| length: short (< 12 words) | 323 | 0.732 | 0.753 |
| script: Devanagari Hindi | 174 | 0.605 | 0.634 |
| script: romanised Hinglish | 2,922 | 0.687 | 0.696 |

Findings:

- **Neutral is the hard class.** Its per-class F1 is 0.59, against 0.73 for negative and 0.77 for positive.
  The commonest mistakes are neutral → negative (244), negative → neutral (220), positive → neutral (219). Many SentiMix "neutral" tweets are greetings and prayers that read as positive.
- **Devanagari Hindi:** accuracy is high (0.91), but macro-F1 is low (0.61). IndicSentiment has very few neutral reviews, so one wrong neutral moves the macro average a lot. With only 174 sentences, this slice is noisy.
- **Low code-mixing is harder than heavy mixing.** Mostly-English or mostly-Hindi tweets in this dataset are often short and context-free.
- **The student agrees with the teacher on 83% of sentences.** Of the 535 disagreements, the student is right 230 times, the teacher 262, and both are wrong 43.
  It even beats the teacher on tweets with emoji.

The website lists the model's most confident mistakes. Offensive, religious and political tweets are filtered from that display.

## 8. Stretch goal: a 0.5B LLM with LoRA

[`src/tez/llm.py`](src/tez/llm.py) fine-tunes **Qwen2.5-0.5B-Instruct** as a sequence classifier with LoRA (r = 16, on q/k/v/o, 2.2M trainable weights).
To fit the CPU time budget, it trains on a stratified 6,000-row subset for one epoch (32 min).

| | Qwen2.5-0.5B + LoRA | Tez student (INT8) |
|---|---:|---:|
| Test macro-F1 | 0.598 | **0.697** |
| p50 latency, one sentence (4 threads) | 295 ms | **5.4 ms** |
| Size | 1976 MB | **104 MB** |
| CPU-hours per million sentences | 81.8 | **7.52** |

The comparison is not fully fair: the LLM saw 41% of the training data, for one epoch. But it is the honest CPU budget comparison.
For a narrow 3-label task, a distilled encoder is **~11× cheaper to run** and more accurate.

## ▶️ Run it yourself

```bash
git clone https://github.com/amannraj0/Tez && cd Tez
make setup                 # Python 3.12 venv (uv) + website packages
make serve                 # API + website on http://localhost:8000, using the committed model
# or with Docker
docker build -t tez . && docker run -p 8000:8000 tez
```

To reproduce training, you have two options. On GitHub, run **Actions → "Train, distil, optimise, benchmark" → Run workflow**; it takes about 2.5 h on free runners. Locally:

```bash
make data teacher students optimize   # ~3 h on 4 CPU cores
make llm                              # stretch goal
make test                             # ruff + pytest
make loadtest                         # Locust, batching on vs off (needs Docker)
```

**Deploy:** [`render.yaml`](render.yaml) is a Render Blueprint (free Docker web service). Render rebuilds the image on every push to `main`.

**CI/CD:**

- [`ci.yml`](.github/workflows/ci.yml) runs lint and 16 tests, builds the Docker image, smoke-tests it and runs a 30 s Locust test.
- [`codeql.yml`](.github/workflows/codeql.yml) runs a security scan.
- [`loadtest.yml`](.github/workflows/loadtest.yml) runs after every pipeline run.
- [`optimize.yml`](.github/workflows/optimize.yml) re-runs export and benchmarking on already-trained models.

The tests include a check that a student built from *all* teacher layers reproduces the teacher's logits exactly. That check proves the layer-copy and vocabulary-trim code is correct.

## 📁 Repository map

```
src/tez/
  data.py         download, verify, clean, split            text.py        cleaning, script detection, code-mixing index
  teacher.py      MuRIL full / LoRA fine-tuning             distill.py     vocabulary trim, layer copy, KD loss
  export.py       ONNX export, fusion, INT8 (mixed)         quant_study.py the INT8 sensitivity study
  benchmark.py    latency / throughput / size harness       errors.py      slice analysis, confident mistakes
  llm.py          Qwen2.5-0.5B + LoRA                        pipeline.py    stages + production rule
  runtime.py      one predictor interface for every variant
  serving/        FastAPI app, micro-batcher
web/              React + Vite + Tailwind + Motion website
results/          every measured number (JSON), committed by the pipeline
models/serving/   the production model + tokenizer + model card
tests/  tools/    pytest suite; Locust load test; README generator
docs/             EXPLAINED.md (zero-background guide) and images
```

## 🧩 Design decisions and limitations

- **CPU only, on purpose.** Training and benchmarks run on free GitHub Actions runners, so anyone can reproduce every number without a GPU.
  The cost is short training runs: 3 epochs for the teacher, and a data subset for the LLM.
- **The rule came before the results.** "Within 0.02 macro-F1 of the teacher" was fixed in code before the final run, and the quantisation settings were chosen on validation. Test scores were not used to tune anything.
- **ONNX Runtime APIs are used directly** (export, `onnxruntime.transformers` optimiser, `quantize_dynamic`) rather than through Hugging Face Optimum. I needed node-level control to exclude the FFN-output MatMuls; Optimum wraps the same quantiser.
- **Dataset quality caps the score.** SentiMix labels are noisy. Published SemEval-2020 systems scored around 0.75 F1 on this task with ensembles and extra data, and this single model gets 0.71.
- **Not done:** a Hugging Face Space (the Render demo covers it) and static INT8 with calibration (dynamic INT8 needs no calibration data and was good enough once the outliers were handled).

## 🎤 For interviewers

<details><summary><b>What did you actually build, in one minute?</b></summary>

A Hindi/Hinglish sentiment classifier, plus the pipeline to make it cheap.
I fine-tuned MuRIL (0.708 macro-F1) and distilled it into a 6-layer student with a vocabulary cut from 197k to 23k pieces.
I then exported the student to ONNX and quantised it to INT8.
The result is 5.1× faster per sentence on one thread (7.69× on 4) and 9× smaller, with 0.697 macro-F1. Every step is benchmarked on the same machine with p50/p95/p99.
It is served with FastAPI and micro-batching, load-tested with Locust, and the whole pipeline runs on GitHub Actions CPUs.
</details>

<details><summary><b>What was the hardest problem?</b></summary>

Plain INT8 dropped accuracy by 4 to 7 points. I quantised one group of layers at a time on the validation set and found the feed-forward output projection was responsible.
Its activations have outliers, so a single 8-bit scale wastes most of its range. Keeping those few MatMuls in FP32 recovered the accuracy, and the model kept most of the speed-up.
</details>

<details><summary><b>Why distil instead of just training a small model?</b></summary>

It is measured: the 4-layer student trained only on labels scores 1.1 points lower than the same student trained on the teacher's soft labels.
The student also starts as a copy of teacher layers, not from random weights, so it inherits the language knowledge.
</details>

<details><summary><b>How do you know the speed numbers are fair?</b></summary>

- Every variant runs in one process on one machine.
- Each gets 30 warm-up calls, then real test sentences one at a time.
- Tokenisation is included in the timing.
- I report p50, p95 and p99, at 1 thread and 4 threads.
- Machine and library versions are recorded in `results/summary.json`.
</details>

<details><summary><b>Did batching help?</b></summary>

I measured it rather than assuming it; the numbers are in section 6.
The first version had a bug: the 4 ms wait started from when the first request was *queued*, so under load every batch had size 1. The load test (average batch 1.0) exposed it.
After the fix, plain batching was *slower* than one request at a time (0.71× throughput), because every batch was padded to its longest tweet.
Sorting by length and running chunks of 8 inside each batch fixed that. Batching now gives 1.16× the throughput with lower p50 and p99 on 2 CPUs.
The gain is modest because ONNX Runtime already parallelises a single call across both cores.
</details>

<details><summary><b>How would you scale this to production?</b></summary>

- Run one worker per core with `intra_op_threads=1`, and scale horizontally behind a load balancer.
- Use static INT8 or a 4-layer student for tighter latency budgets.
- Cache results for repeated texts.
- Collect production data with active learning, especially for the neutral class.
- Add a drift monitor on the predicted-label distribution and the code-mixing index.
</details>

<details><summary><b>What would you improve next?</b></summary>

- Clean up the neutral labels; that is the biggest error source.
- Train on more Devanagari data.
- Try intermediate-layer distillation (hidden-state and attention losses, as in TinyBERT).
- Try QAT (quantisation-aware training), so the model learns to tolerate INT8 instead of excluding layers.
- Fine-tune the LLM on the full data, for a fully fair comparison.
</details>

## 📚 New to this?

Read **[docs/EXPLAINED.md](docs/EXPLAINED.md)**. It explains the project from zero, covering what a transformer, distillation, ONNX, INT8 and p99 are, with a glossary.

## Licences and credits

- **Code:** MIT ([LICENSE](LICENSE)).
- **Data:** SentiMix © the SemEval-2020 Task 9 authors, CC BY 4.0; IndicSentiment © AI4Bharat, CC0.
- **Teacher base:** [google/muril-base-cased](https://huggingface.co/google/muril-base-cased), Apache-2.0.
- **LLM base:** [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0.

Built by **Aman Raj** (B.Tech CSE, BIT Mesra) · [GitHub](https://github.com/amannraj0)
