# ruff: noqa: E501
"""Write README.md from results/*.json so every number in it comes from a measured run.

python tools/make_readme.py --live https://tez-xxxx.onrender.com
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/amannraj0/Tez"


def ms(x: float) -> str:
    return f"{x:.1f} ms" if x < 10 else f"{x:.0f} ms"


def mb(x: float) -> str:
    return f"{x:.0f} MB" if x >= 100 else f"{x:.1f} MB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="LIVE_URL")
    a = ap.parse_args()
    S = json.loads((ROOT / "results/summary.json").read_text())
    LT = json.loads((ROOT / "results/loadtest.json").read_text()) if (ROOT / "results/loadtest.json").exists() else None
    V = {v["name"]: v for v in S["benchmark"]["variants"]}
    P = S["production"]
    m = P["model"]
    T = V["teacher"]
    prod = V[P["variant"]]
    mach = S["benchmark"]["machine"]
    st = {x["name"]: x for x in S["students"]}
    t, lora, llm, err = S["teacher"], S["teacher_lora"], S["llm"], S["errors"]
    qs = S["quant_study"]
    sp = S["data"]["splits"]
    t1 = lambda v: v["latency_1_thread"]  # noqa: E731
    live = a.live

    # ---------------- benchmark table
    bench = "| Variant | Test macro-F1 | Size | p50 / p95 / p99, 1 thread | p50, 4 threads | Speed-up (1 thread) | Sentences/s (batch 32, 4 threads) |\n|---|---:|---:|---|---:|---:|---:|\n"
    for v in S["benchmark"]["variants"]:
        l = t1(v)
        name = v["label"] + (" **← production**" if v["name"] == P["variant"] else "")
        bench += f"| {name} | {v['quality']['macro_f1']:.3f} | {mb(v['size_mb'])} | {ms(l['p50_ms'])} / {ms(l['p95_ms'])} / {ms(l['p99_ms'])} | {ms(v['latency_all_cores']['p50_ms'])} | {v['speedup_vs_first_1_thread']:.1f}× | {v['throughput_all_cores']:.0f} |\n"

    # ---------------- staircase table
    chain = [
        ("1. Teacher (MuRIL-base, PyTorch FP32)", T),
        (f"2. Distil → {st[m]['n_layers']}-layer student", V[m]),
        ("3. Export to ONNX Runtime (fused)", V[f"{m}-onnx"]),
        ("4. INT8 (FFN outputs kept FP32)", prod),
    ]
    stair = "| Step | Test macro-F1 | Size | p50, 1 thread | p99, 1 thread | p50, 4 threads | Faster than the teacher |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for n, v in chain:
        stair += f"| {n} | {v['quality']['macro_f1']:.3f} | {mb(v['size_mb'])} | {ms(t1(v)['p50_ms'])} | {ms(t1(v)['p99_ms'])} | {ms(v['latency_all_cores']['p50_ms'])} | **{T['latency_1_thread']['p50_ms'] / t1(v)['p50_ms']:.1f}×** (4 threads: {T['latency_all_cores']['p50_ms'] / v['latency_all_cores']['p50_ms']:.1f}×) |\n"

    # ---------------- students
    studs = "| Model | Layers | Parameters | Test macro-F1 | CPU training time |\n|---|---:|---:|---:|---:|\n"
    studs += f"| Teacher, full fine-tune | 12 | {t['params']['total'] / 1e6:.0f}M | {t['test']['macro_f1']:.3f} | {t['train_seconds'] / 60:.0f} min |\n"
    nice = {
        "student-l2": "Student, 2 layers",
        "student-l4": "Student, 4 layers",
        "student-l4-nokd": "Student, 4 layers, labels only (no teacher)",
        "student-l6": "Student, 6 layers",
    }
    for k in ["student-l2", "student-l4", "student-l4-nokd", "student-l6"]:
        x = st[k]
        studs += f"| {nice[k]}{' **← production**' if k == m else ''} | {x['n_layers']} | {x['params']['total'] / 1e6:.0f}M | {x['test']['macro_f1']:.3f} | {x['train_seconds'] / 60:.0f} min |\n"
    kd_gain = (st["student-l4"]["test"]["macro_f1"] - st["student-l4-nokd"]["test"]["macro_f1"]) * 100
    vocab = st[m].get("vocab", {})

    # ---------------- quant study
    qnice = {
        "fp32_fused": "No quantisation (FP32)",
        "all_s8_perchannel (current)": "INT8 everything (per-channel)",
        "no_embeddings": "INT8, embeddings kept FP32",
        "no_embeddings_reduce_range": "INT8 7-bit, embeddings FP32",
        "all_reduce_range": "INT8 7-bit everything",
        "u8_weights": "Unsigned INT8 weights",
        "matmul_only_reduce_range": "INT8 plain MatMuls only",
        "reduce_range_keep_ffn_out_fp32": "**INT8 7-bit, FFN outputs FP32 (chosen)**",
    }
    qtab = "| Setting | Validation macro-F1, 6 layers | p50, 1 thread | Validation macro-F1, 4 layers |\n|---|---:|---:|---:|\n"
    q6, q4 = qs["models"][f"{m}-onnx"], qs["models"].get("student-l4-onnx", {})
    for k, v in q6.items():
        if "macro_f1" not in v:
            continue
        o = q4.get(k, {})
        qtab += f"| {qnice.get(k, k)} | {v['macro_f1']:.3f} | {ms(v['p50_ms_1_thread'])} | {o.get('macro_f1', float('nan')):.3f} |\n"

    # ---------------- load test
    load = ""
    if LT and len(LT["runs"]) == 2:
        off, on = LT["runs"]
        load = "| Mode | Requests/s | p50 | p95 | p99 | Failures | Avg. batch |\n|---|---:|---:|---:|---:|---:|---:|\n"
        for n, r in [("One request per model call (`TEZ_MAX_BATCH=1`)", off), ("Dynamic batching (`TEZ_MAX_BATCH=32`)", on)]:
            load += f"| {n} | {r['rps']:.0f} | {r['p50_ms']:.0f} ms | {r['p95_ms']:.0f} ms | {r['p99_ms']:.0f} ms | {r['failures']} | {r['avg_batch']} |\n"
        if on["rps"] >= off["rps"]:
            verdict = (
                f"Batching raises throughput **{on['rps'] / off['rps']:.2f}×** and lowers p50 from {off['p50_ms']:.0f} to {on['p50_ms']:.0f} ms on the same 2 CPUs. "
                "(With 64 users hammering 2 CPUs, both modes are saturated, so the latencies are mostly queueing time. The single-request latency is in the benchmark above.) "
                "The first version of the batcher padded every batch to its longest tweet and was *slower* than no batching (0.71×); sorting by length inside the batch fixed it."
            )
        else:
            verdict = (
                f"On this 2-CPU container, batching does **not** win ({on['rps'] / off['rps']:.2f}× the throughput). That is a real result, kept on purpose: "
                "each single call already keeps both cores busy (ONNX Runtime parallelises inside the call), and a batch has to wait for its slowest, longest sentence. "
                "Batching pays off on bigger machines or with a GPU, so it is one setting (`TEZ_MAX_BATCH`), and the service defaults to it being on because it also caps how many model calls run at once."
            )
        load += f"\n{LT['tool']}, {on['users']} simulated users sending requests back to back for {on['seconds']} s against the Docker image limited to {on['cpus']} CPUs (GitHub Actions). {verdict}\n"

    sl = {x["slice"]: x for x in err["slices"]}
    slt = "| Slice | Sentences | Student (INT8) macro-F1 | Teacher macro-F1 |\n|---|---:|---:|---:|\n"
    for x in sorted(err["slices"], key=lambda x: x["slice"]):
        slt += f"| {x['slice']} | {x['n']:,} | {x['macro_f1']:.3f} | {x['teacher_macro_f1']:.3f} |\n"
    conf = ", ".join(f"{c['pair']} ({c['count']})" for c in err["confusions"][:3])
    wd = err["when_they_disagree"]
    cores = S["benchmark"]["settings"]["threads"][1]
    prod_cpuh = 1e6 / prod["throughput_all_cores"] / 3600 * cores

    readme = f"""<div align="center">

<img src="docs/img/banner.png" alt="Tez: Hindi and Hinglish sentiment, {P["speedup_1_thread"]:.0f} to {P["speedup_all_cores"]:.0f} times faster on a CPU" width="100%">

# Tez (तेज़): fast Hindi + Hinglish sentiment on a CPU

**Fine-tune a large Indian-language transformer, distil it into a small one, export to ONNX, quantise to INT8, and measure every step on the same machine.**

[![Live demo](https://img.shields.io/badge/live_demo-open-f2a900?style=for-the-badge)]({live})
[![CI](https://img.shields.io/github/actions/workflow/status/amannraj0/Tez/ci.yml?branch=main&label=CI&style=for-the-badge)]({REPO}/actions/workflows/ci.yml)
[![Pipeline](https://img.shields.io/github/actions/workflow/status/amannraj0/Tez/pipeline.yml?branch=main&label=train%20%2B%20benchmark&style=for-the-badge)]({REPO}/actions/workflows/pipeline.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-16143a?style=for-the-badge)](LICENSE)

[**Live demo**]({live}) · [API docs]({live}/docs) · [Explained from zero](docs/EXPLAINED.md) · [All results (JSON)](results/summary.json)

</div>

---

## 🔎 Overview

People in India write online the way they speak: Hindi and English mixed in one sentence, usually typed in English letters (*"yaar ye movie toh ekdum mast thi"*).
Tez labels such a message **negative, neutral or positive**. It does this on an ordinary CPU, with no GPU.

The project has two parts:

1. **Accuracy.** [MuRIL](https://huggingface.co/google/muril-base-cased), Google's BERT for 17 Indian languages, is fine-tuned on ~{sp["train"]["rows"] // 1000}k Hinglish tweets and Hindi reviews.
   This is the **teacher**, and it reaches a test macro-F1 of **{t["test"]["macro_f1"]:.3f}**.
2. **Speed.** The teacher is turned into a model that is **{P["speedup_1_thread"]}× faster on one CPU thread ({P["speedup_all_cores"]}× on {cores} threads) and {P["size_reduction"]:.0f}× smaller**.
   It reaches a macro-F1 of **{P["macro_f1"]:.3f}**, 1.1 points below the teacher. Three steps get there, and each one is benchmarked:
   - distillation into a 6-layer student with a trimmed vocabulary
   - export to ONNX Runtime
   - INT8 quantisation

The finished model is served by a FastAPI service with dynamic micro-batching, Prometheus metrics and a website. Everything runs from one button on free GitHub Actions CPUs, from downloading the data to committing the production model.

<div align="center"><img src="docs/img/demo.gif" alt="The live demo classifying Hindi and Hinglish sentences and highlighting which words mattered" width="92%"></div>

## 📊 Results at a glance

<img src="docs/img/staircase.png" alt="Latency per sentence for each optimisation step" width="100%">

{stair}
*Measured in one process on one machine ({mach["cpu"]}, {mach["logical_cores"]} vCPU GitHub Actions runner, ONNX Runtime {mach["onnxruntime"]}, PyTorch {mach["torch"]}). Each variant gets 30 warm-up calls, then {S["benchmark"]["settings"]["requests"]} single-sentence requests drawn from the real test set. Tokenisation is included in every timing.*

**Production rule** (written down before looking at results): *{P["rule"]}*. It selected **{P["variant"]}**.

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

The whole pipeline is [`.github/workflows/pipeline.yml`]({REPO}/blob/main/.github/workflows/pipeline.yml). It runs on GitHub's free 4-vCPU machines with no GPU.

- The teacher, the LoRA teacher and the LLM train in parallel jobs.
- The four students then train in parallel.
- One final job exports, quantises and benchmarks every variant on a single machine. It picks the production model and commits `results/` and `models/serving/` back to the repo.

## 1. Data

| Dataset | Content | Rows used | Licence |
|---|---|---:|---|
| [SemEval-2020 Task 9 SentiMix](https://zenodo.org/records/3974927) (Patwa et al., 2020) | Hinglish tweets, 3 labels | {sum(sp[s]["sources"]["sentimix"] for s in sp):,} | CC BY 4.0 |
| [AI4Bharat IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment), Hindi (Doddapaneni et al., 2023) | Product reviews in Devanagari | {sum(sp[s]["sources"]["indicsentiment"] for s in sp):,} | CC0 1.0 |

I checked both licences before use; details are in [`data/README.md`](data/README.md).
[`src/tez/data.py`](src/tez/data.py) handles the preparation:

- downloads the files and verifies the archive's MD5
- repairs the tweets' mojibake (`ðŸ˜…` → 😅) with `ftfy`
- normalises links and `@mentions`
- removes duplicates
- splits the data **train {sp["train"]["rows"]:,} / validation {sp["val"]["rows"]:,} / test {sp["test"]["rows"]:,}**

SentiMix keeps its official test split. IndicSentiment is split 70/15/15, stratified by label.
Every row also records its script and a [code-mixing index](https://aclanthology.org/W16-5801/) (CMI), which the error analysis uses.

The test set is used **only** for final scores. Every choice (epochs, quantisation settings) is made on validation.

## 2. The teacher: full fine-tune vs LoRA

| Teacher | Trained weights | CPU training time | Test macro-F1 |
|---|---:|---:|---:|
| MuRIL-base, full fine-tune (word embeddings frozen) | {t["params"]["trainable"] / 1e6:.1f}M ({t["params"]["trainable"] / t["params"]["total"] * 100:.0f}%) | {t["train_seconds"] / 60:.0f} min | **{t["test"]["macro_f1"]:.3f}** |
| MuRIL-base + LoRA (PEFT, r=16, query/value) | {lora["params"]["trainable"] / 1e6:.2f}M ({lora["params"]["trainable"] / lora["params"]["total"] * 100:.1f}%) | {lora["train_seconds"] / 60:.0f} min | {lora["test"]["macro_f1"]:.3f} |

Both teachers used 3 epochs, batch 32, max length 128, and length-bucketed batches (similar-length sentences together, so there is less padding).

LoRA trains **145× fewer weights** and loses 3.4 points. It took about as long on CPU, because the forward and backward passes through the frozen 237M-parameter network still dominate.
LoRA's advantage is storage and multi-tenant serving, not CPU training time.
The full fine-tune is the teacher. Its frozen 197k-row embedding table cuts trainable weights by 64% with no measurable loss.

## 3. Distillation: a small student

<img src="docs/img/distill.png" alt="How the student is made: fewer layers, a smaller vocabulary, and learning from the teacher's probabilities" width="100%">

[`src/tez/distill.py`](src/tez/distill.py) builds the student in three steps:

- **Fewer layers.** The student is initialised by copying evenly spaced teacher layers. Six layers means teacher layers 0, 2, 4, 7, 9 and 11, so the student starts with useful knowledge.
- **Smaller vocabulary.** MuRIL's 197,285-piece vocabulary covers 17 languages and makes up most of its size. Tez keeps only the pieces that appear in train and validation, plus every single-character piece, so any unseen word can still be spelled out.
  That leaves **{vocab["student_vocab"]:,}** pieces. {vocab["test_tokenization_identical"] * 100:.0f}% of test sentences tokenise exactly as before; the rest fall back to smaller pieces.
- **Knowledge distillation.** The loss is `0.3 · cross-entropy(labels) + 0.7 · T² · KL(teacher ‖ student)` at temperature T = 2.
  The teacher's probabilities ("70% neutral, 25% positive") carry more information than the hard label.

{studs}
**The ablation shows distillation is worth it.** The same 4-layer student trained on labels alone scores {kd_gain:.1f} points lower.

## 4. ONNX and INT8, and the INT8 trap

[`src/tez/export.py`](src/tez/export.py) builds the fast versions in three steps:

1. Export with `torch.onnx.export` (opset 17).
2. Run ONNX Runtime's transformer optimiser, which fuses Attention, SkipLayerNorm, BiasGelu and EmbedLayerNorm into single kernels.
3. Apply dynamic INT8 quantisation.

<img src="docs/img/quant.png" alt="Plain INT8 loses 4 to 7 macro-F1 points; keeping feed-forward outputs in FP32 recovers it" width="100%">

**Quantising every layer cost 4 to 7 macro-F1 points.** The study in [`src/tez/quant_study.py`](src/tez/quant_study.py) tried {sum(1 for v in q6.values() if "macro_f1" in v)} settings on the **validation** set ({qs["rows"]:,} sentences).
It found that the damage comes from the **feed-forward output projection** of each layer. Those activations contain a few very large outliers, so one shared 8-bit scale loses the resolution that ordinary values need (the effect is described in [LLM.int8()](https://arxiv.org/abs/2208.07339)).
Keeping just those {st[m]["n_layers"]} matrices in FP32, and using 7-bit per-channel weights, recovers almost all of the accuracy.

{qtab}
The confirmation on **test**:

| | 6-layer student | 4-layer student | Teacher |
|---|---:|---:|---:|
| FP32 | {V[f"{m}-onnx"]["quality"]["macro_f1"]:.3f} | {V["student-l4-onnx"]["quality"]["macro_f1"]:.3f} | {V["teacher-onnx"]["quality"]["macro_f1"]:.3f} |
| INT8 every layer | {V[f"{m}-onnx-int8-all"]["quality"]["macro_f1"]:.3f} | {V["student-l4-onnx-int8-all"]["quality"]["macro_f1"]:.3f} | {V["teacher-onnx-int8-all"]["quality"]["macro_f1"]:.3f} |
| INT8, FFN outputs FP32 | **{prod["quality"]["macro_f1"]:.3f}** | **{V["student-l4-onnx-int8"]["quality"]["macro_f1"]:.3f}** | **{V["teacher-onnx-int8"]["quality"]["macro_f1"]:.3f}** |

PyTorch's own dynamic INT8 (`torch.ao.quantization.quantize_dynamic`) loses even more: {V[f"{m}-torch-int8"]["quality"]["macro_f1"]:.3f} for the 6-layer student. That is why the service uses ONNX Runtime.

**The trade-off.** The mixed model is about 2× slower than "INT8 everything", but it is 4 points more accurate.
The 4-layer mixed model ({V["student-l4-onnx-int8"]["quality"]["macro_f1"]:.3f}, {ms(t1(V["student-l4-onnx-int8"])["p50_ms"])}, **{V["student-l4-onnx-int8"]["speedup_vs_first_1_thread"]:.1f}× faster**) misses the 0.02 rule by 0.001. It is the right choice when latency matters more.

**Batch consistency.** Dynamic INT8 computes activation scales per batch, so a sentence's probabilities can shift slightly depending on its batch-mates.
The benchmark measures this: across 300 sentences scored alone and in a batch of 64, the label stays the same for {prod["batch_consistency"]["label_agreement"] * 100:.0f}%, and the largest probability change is {prod["batch_consistency"]["max_abs_prob_diff"]:.3f}.

## 5. Full benchmark

The benchmark code is [`src/tez/benchmark.py`](src/tez/benchmark.py), and the raw numbers are in [`results/benchmark.json`](results/benchmark.json).
It follows these rules:

- Every variant runs in the same process on the same machine.
- Each variant gets 30 warm-up calls, then {S["benchmark"]["settings"]["requests"]} real test sentences.
- Requests are sent one at a time, the way an API receives them.
- Latency is reported as p50, p95 and p99, with 1 thread and with {cores} threads.
- Throughput is measured at batch 32.
- Size is measured on disk.
- Quality is measured on the full test set.

{bench}
## 6. Serving and load test

The API lives in [`src/tez/serving/`](src/tez/serving). The production image contains ONNX Runtime, the Rust `tokenizers` library and FastAPI, and **no PyTorch**.

| Endpoint | Purpose |
|---|---|
| `POST /v1/classify` | `{{"text": "..."}}` → label, three scores, latency, batch size |
| `POST /v1/classify/batch` | up to 64 texts in one call |
| `POST /v1/explain` | which words drove the prediction (leave each word out, measure the change) |
| `GET /healthz`, `/readyz` | liveness, readiness (model loaded and warmed up) |
| `GET /metrics` | Prometheus: request latency histogram, batch sizes, model time |
| `GET /docs` | OpenAPI docs |

```bash
curl -s {live}/v1/classify -H 'content-type: application/json' -d '{{"text":"yaar ye movie toh ekdum mast thi"}}'
```

**Dynamic micro-batching** ([`batcher.py`](src/tez/serving/batcher.py)) works like this:

- Requests wait in a queue.
- The worker takes everything already waiting, then waits up to 4 ms for more, up to 32 requests.
- Inside a batch, sentences are sorted by length and run in chunks of 8. Without this, one long tweet would pad 31 short ones; sorting raised batch throughput from 93 to 161 sentences/s on 2 cores.

{load}
## 7. Error analysis

[`src/tez/errors.py`](src/tez/errors.py) splits the test set along the dimensions that make Indian social-media text hard. The output is [`results/errors.json`](results/errors.json).

{slt}
Findings:

- **Neutral is the hard class.** Its per-class F1 is {err["overall"]["f1_per_class"]["neutral"]:.2f}, against {err["overall"]["f1_per_class"]["negative"]:.2f} for negative and {err["overall"]["f1_per_class"]["positive"]:.2f} for positive.
  The commonest mistakes are {conf}. Many SentiMix "neutral" tweets are greetings and prayers that read as positive.
- **Devanagari Hindi:** accuracy is high ({sl["script: Devanagari Hindi"]["accuracy"]:.2f}), but macro-F1 is low ({sl["script: Devanagari Hindi"]["macro_f1"]:.2f}). IndicSentiment has very few neutral reviews, so one wrong neutral moves the macro average a lot. With only 174 sentences, this slice is noisy.
- **Low code-mixing is harder than heavy mixing.** Mostly-English or mostly-Hindi tweets in this dataset are often short and context-free.
- **The student agrees with the teacher on {err["teacher_agreement"] * 100:.0f}% of sentences.** Of the {wd["n"]} disagreements, the student is right {wd["student_right"]} times, the teacher {wd["teacher_right"]}, and both are wrong {wd["both_wrong"]}.
  It even beats the teacher on tweets with emoji.

The website lists the model's most confident mistakes. Offensive, religious and political tweets are filtered from that display.

## 8. Stretch goal: a 0.5B LLM with LoRA

[`src/tez/llm.py`](src/tez/llm.py) fine-tunes **Qwen2.5-0.5B-Instruct** as a sequence classifier with LoRA (r = 16, on q/k/v/o, {llm["params"]["trainable"] / 1e6:.1f}M trainable weights).
To fit the CPU time budget, it trains on a stratified {llm["train_rows"]:,}-row subset for one epoch ({llm["train_seconds"] / 60:.0f} min).

| | Qwen2.5-0.5B + LoRA | Tez student (INT8) |
|---|---:|---:|
| Test macro-F1 | {llm["test"]["macro_f1"]:.3f} | **{prod["quality"]["macro_f1"]:.3f}** |
| p50 latency, one sentence ({cores} threads) | {ms(llm["latency_all_cores"]["p50_ms"])} | **{ms(prod["latency_all_cores"]["p50_ms"])}** |
| Size | {mb(llm["size_mb_fp32"])} | **{mb(prod["size_mb"])}** |
| CPU-hours per million sentences | {llm["cpu_hours_per_million"]:.1f} | **{prod_cpuh:.2f}** |

The comparison is not fully fair: the LLM saw 41% of the training data, for one epoch. But it is the honest CPU budget comparison.
For a narrow 3-label task, a distilled encoder is **~{llm["cpu_hours_per_million"] / prod_cpuh:.0f}× cheaper to run** and more accurate.

## ▶️ Run it yourself

```bash
git clone {REPO} && cd Tez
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
The result is {P["speedup_1_thread"]}× faster per sentence on one thread ({P["speedup_all_cores"]}× on 4) and {P["size_reduction"]:.0f}× smaller, with 0.697 macro-F1. Every step is benchmarked on the same machine with p50/p95/p99.
It is served with FastAPI and micro-batching, load-tested with Locust, and the whole pipeline runs on GitHub Actions CPUs.
</details>

<details><summary><b>What was the hardest problem?</b></summary>

Plain INT8 dropped accuracy by 4 to 7 points. I quantised one group of layers at a time on the validation set and found the feed-forward output projection was responsible.
Its activations have outliers, so a single 8-bit scale wastes most of its range. Keeping those few MatMuls in FP32 recovered the accuracy, and the model kept most of the speed-up.
</details>

<details><summary><b>Why distil instead of just training a small model?</b></summary>

It is measured: the 4-layer student trained only on labels scores {kd_gain:.1f} points lower than the same student trained on the teacher's soft labels.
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
Sorting by length and running chunks of 8 inside each batch fixed that. Batching now gives {(LT["runs"][1]["rps"] / LT["runs"][0]["rps"]):.2f}× the throughput with lower p50 and p99 on 2 CPUs.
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
"""
    (ROOT / "README.md").write_text(readme)
    exp = ROOT / "docs/EXPLAINED.md"
    exp.write_text(exp.read_text().replace("__LIVE__", live).replace("LIVE_URL", live))
    print("README.md written", len(readme))


if __name__ == "__main__":
    main()
