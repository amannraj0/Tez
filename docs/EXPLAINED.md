# Tez, explained from zero

No machine-learning background needed. Read top to bottom in about 20 minutes. Each part ends with **"Where this lives"**, pointing to the file that does it.

[← Back to the README](../README.md) · [Open the live demo](https://tez-3t8r.onrender.com)

---

## Part 1: The problem

Millions of Indians write online the way they speak: a mix of Hindi and English, often typed in English letters.

> *"Yaar ye movie toh ekdum mast thi, must watch!"* (Friend, this movie was totally great, must watch!)

Companies want to know whether such a message is **positive, negative or neutral**: to spot angry customers, track reactions to a product, or moderate a community.
This is called **sentiment classification**. Two things make it hard here:

1. **Language.** Most AI models are trained mostly on English. Hinglish mixes two languages inside one sentence and spells Hindi words in English letters, inconsistently ("accha", "acha", "achha").
2. **Cost.** Good language models are big. Running one for every message on ordinary servers (CPUs, not expensive GPUs) is slow and costly.

Tez tackles both: it uses a model built for Indian languages, then makes it **many times faster** while keeping its accuracy, and measures every step.

---

## Part 2: The data

| Dataset | What | How much | Licence |
|---|---|---|---|
| SemEval-2020 SentiMix | Hinglish tweets, labelled positive / neutral / negative by people | 20,000 | CC BY 4.0 |
| AI4Bharat IndicSentiment | Hindi product reviews in Devanagari script | 1,156 | CC0 |

The tweets came with a few problems that the code fixes: emojis were garbled ("ðŸ˜…" instead of 😅), and links and user names add noise. Both datasets are
split into **train** (to learn from), **validation** (to make choices like "when to stop training") and **test** (only used for the final score).

Every tweet also has a **code-mixing index**: 0 means one language only, higher means Hindi and English are mixed more evenly. We use it later to see where the model struggles.

**Where this lives:** [`src/tez/data.py`](../src/tez/data.py), [`src/tez/text.py`](../src/tez/text.py)

---

## Part 3: The teacher

We start from **MuRIL**, a model Google trained on 17 Indian languages, including text written in English letters. It already "knows" Hindi and Hinglish; we only have to teach it our task.
This is **fine-tuning**: show it thousands of labelled examples and adjust its internal numbers (weights) a little after each batch.

MuRIL is a *transformer* with 12 layers and 237 million weights. Two ways of fine-tuning it are compared:

- **Full fine-tuning**: adjust nearly every weight.
- **LoRA** (Low-Rank Adaptation): freeze the original weights and train small add-on matrices, about 1% of the size. Cheaper to store, usually a little less accurate.

The fine-tuned MuRIL is our **teacher**: accurate, but big and slow.

**Where this lives:** [`src/tez/teacher.py`](../src/tez/teacher.py)

---

## Part 4: Measuring accuracy

The score used everywhere is **macro-F1**:

- For each label, **precision** asks "of the messages I called positive, how many really were?" and **recall** asks "of the truly positive messages, how many did I find?".
- **F1** combines the two into one number per label (1.0 is perfect).
- **Macro-F1** averages the three labels equally, so the model can't look good by being right only about the most common label.

---

## Part 5: Making it smaller: distillation

A **student** model learns from the teacher. Three ideas make it small:

1. **Fewer layers.** The student keeps only a few of the teacher's 12 layers (for example 4: layers 0, 4, 7 and 11). It starts as a copy, so it already knows a lot.
2. **A smaller vocabulary.** MuRIL's dictionary has 197,000 word pieces for 17 languages, and that table is most of its size. We keep only the pieces our data uses, plus every single letter and symbol so that any new word can still be spelled out.
3. **Learning from the teacher's opinions.** A label only says "neutral". The teacher says "70% neutral, 25% positive, 5% negative": that hint carries extra information.
   The student learns from both. This is **knowledge distillation**.

To prove step 3 matters, we also train the same small student on labels only and compare.

**Where this lives:** [`src/tez/distill.py`](../src/tez/distill.py)

---

## Part 6: Making it faster: ONNX and INT8

- **ONNX** is a standard file format for models. **ONNX Runtime** runs it with optimisations: for example, it merges many small steps of the attention calculation into one fast step (*operator fusion*).
- **INT8 quantisation** stores each weight as an 8-bit whole number instead of a 32-bit decimal. The file becomes about 4× smaller and the CPU does the maths faster.

**The catch, and what we did about it.** Quantising *every* layer cost 4 to 7 macro-F1 points (the 6-layer student fell from 0.699 to 0.656).
8-bit numbers only have 256 possible values, so each layer's numbers are squeezed onto one scale. In one kind of layer, the *feed-forward output*, a handful of values are
huge ("outliers"); the scale has to stretch to fit them and every ordinary value loses precision.
We tried seven settings on the **validation** set (never the test set, so the final score stays honest) and found that keeping only those feed-forward output layers
in 32-bit gets almost all of the accuracy back (0.697) while the model is still 5× faster and 9× smaller than the teacher.

**Where this lives:** [`src/tez/export.py`](../src/tez/export.py), the study in [`src/tez/quant_study.py`](../src/tez/quant_study.py) → [`results/quant_study.json`](../results/quant_study.json)

---

## Part 7: Measuring speed fairly

Speed numbers are easy to fake by accident. The benchmark follows simple rules:

- **Same machine** for every variant, in one run.
- **Warm-up** first (the first calls are always slower).
- **Real test sentences**, one at a time, like real users, with the time to split the text into tokens included.
- Report **p50 / p95 / p99**: the time that 50%, 95% and 99% of requests stay under. p99 matters because slow requests are what users notice.
- Repeat with **1 CPU thread** (one server worker) and with **all cores**.

**Where this lives:** [`src/tez/benchmark.py`](../src/tez/benchmark.py)

---

## Part 8: Serving it

The production model runs behind a small web API (**FastAPI**). Send it text, get back the label and the scores.

Under load, it uses **dynamic batching**: requests that arrive within 4 milliseconds of each other are scored together in one model call. Inside each batch, sentences are sorted
by length so short ones are not padded to the longest one (without this, batching was actually *slower*).
A **load test** (Locust, 64 users, 2 CPUs) compares batching on and off: with batching the service handled 166 requests per second instead of 143.

The API container has no PyTorch at all: only ONNX Runtime and a fast tokenizer, which keeps it small enough for a free server.

**Where this lives:** [`src/tez/serving/`](../src/tez/serving), [`tools/locustfile.py`](../tools/locustfile.py)

---

## Part 9: Where it fails

A single score hides a lot. The error analysis splits the test set by script (Hinglish vs Devanagari Hindi), by how mixed the languages are, by length and by emoji,
and lists the model's most confident mistakes. Sarcasm ("Great service 🙄") and tweets that mention something without clearly liking or disliking it are the hardest.

**Where this lives:** [`src/tez/errors.py`](../src/tez/errors.py)

---

## Part 10: Would a small LLM do better?

As a stretch goal, a 0.5-billion-parameter language model (Qwen2.5-0.5B) is fine-tuned with LoRA for the same task and compared on accuracy, speed, size and cost.

**Where this lives:** [`src/tez/llm.py`](../src/tez/llm.py)

---

## Part 11: How it all runs

Everything above runs on **GitHub Actions**, GitHub's free computers (4 CPUs, no GPU), from one button. The teacher, the LoRA teacher and the LLM train at the same time;
then four students train at the same time; then one job optimises and benchmarks everything on one machine, picks the production model by a written rule, and commits the results.

**Where this lives:** [`.github/workflows/pipeline.yml`](../.github/workflows/pipeline.yml)

---

## Words to know

| Word | Meaning |
|---|---|
| Model | A program that learned patterns from examples |
| Transformer | The architecture behind modern language models; built from stacked "layers" |
| Fine-tuning | Teaching a pre-trained model a specific task with labelled examples |
| LoRA | Fine-tuning small add-on matrices instead of the whole model |
| Teacher / student | A big accurate model, and a small model trained to imitate it |
| Distillation | Training the student on the teacher's probabilities, not just the labels |
| Vocabulary / token | The word pieces a model knows / one such piece |
| ONNX / ONNX Runtime | A standard model file format / a fast engine that runs it |
| Quantisation (INT8) | Storing weights as 8-bit integers to shrink and speed up the model |
| Macro-F1 | Accuracy score that treats every label equally |
| p50 / p95 / p99 | Latency that 50% / 95% / 99% of requests stay under |
| Dynamic batching | Grouping requests that arrive together into one model call |
| Code-mixing | Switching between languages inside one sentence |

[← Back to the README](../README.md)
