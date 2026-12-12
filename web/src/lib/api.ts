export type Label = "negative" | "neutral" | "positive";
export type Scores = Record<Label, number>;
export type Classify = { label: Label; confidence: number; scores: Scores; latency_ms: number; batch_size: number; model_ms: number; queue_ms: number; script: string };
export type Explain = { label: Label; confidence: number; scores: Scores; words: { word: string; importance: number; pushes: Label }[]; tokens: string[]; latency_ms: number; sentences_scored: number };
export type Quality = { macro_f1: number; accuracy: number; f1_per_class: Scores; confusion: number[][]; n: number };
export type Lat = { p50_ms: number; p95_ms: number; p99_ms: number; mean_ms: number; n: number };
export type Variant = { batch_consistency?: { label_agreement: number; max_abs_prob_diff: number; n: number }; name: string; label: string; stage: string; model: string; kind: string; int8?: boolean; size_mb: number; quality: Quality;
  latency_1_thread: Lat; latency_all_cores: Lat; throughput_1_thread: number; throughput_all_cores: number; speedup_vs_first_1_thread: number; speedup_vs_first_all_cores: number; size_vs_first: number };
export type Student = { name: string; layers: number[]; n_layers: number; alpha: number; train_seconds: number; params: { total: number; trainable: number };
  vocab: { teacher_vocab: number; student_vocab: number; from_data: number; single_chars: number; kept_share: number; test_tokenization_identical: number }; test: Quality; best_val_macro_f1: number };
export type TeacherM = { mode: string; base: string; epochs: number; train_seconds: number; params: { total: number; trainable: number }; test: Quality; best_val_macro_f1: number; threads: number };
export type LLM = { name: string; base: string; train_rows: number; train_seconds: number; params: { total: number; trainable: number }; size_mb_fp32: number; test: Quality;
  latency_all_cores: { p50_ms: number; p95_ms: number; p99_ms: number }; throughput_all_cores_batch32: number; cpu_hours_per_million: number; threads: number };
export type Slice = { slice: string; n: number; macro_f1: number; accuracy: number; teacher_macro_f1?: number };
export type Errors = { model: string; overall: Quality; slices: Slice[]; confusions: { pair: string; count: number }[]; teacher_agreement?: number;
  when_they_disagree?: { n: number; student_right: number; teacher_right: number; both_wrong: number };
  examples: { text: string; gold: Label; predicted: Label; confidence: number; kind: string; cmi: number }[] };
export type LoadRun = { max_batch: number; users: number; seconds: number; cpus: string; requests: number; failures: number; rps: number; p50_ms: number; p95_ms: number; p99_ms: number; avg_batch: number | null };
export type Summary = {
  data: { splits: Record<string, { rows: number; labels: Record<string, number>; sources: Record<string, number>; scripts: Record<string, number> }>; sources: Record<string, { licence: string; citation: string }> };
  teacher: TeacherM; teacher_lora: TeacherM | null; students: Student[]; llm: LLM | null;
  benchmark: { machine: Record<string, string | number>; settings: { warmup: number; requests: number; threads: number[]; throughput_batch: number; test_rows: number }; variants: Variant[] };
  errors: Errors; production: { variant: string; model: string; rule: string; macro_f1: number; teacher_macro_f1: number; size_mb: number; speedup_1_thread: number; speedup_all_cores: number; size_reduction: number; teacher_base: string };
  onnx_ops: Record<string, Record<string, Record<string, number>>>;
  quant_study: { split: string; rows: number; models: Record<string, Record<string, { macro_f1: number; p50_ms_1_thread: number; size_mb: number } | Record<string, number>>> } | null;
  loadtest: { tool: string; runs: LoadRun[]; throughput_gain: number; p99_change: number } | null;
};

async function j<T>(path: string, init?: RequestInit, timeout = 70_000): Promise<T> {
  const c = new AbortController();
  const t = setTimeout(() => c.abort(), timeout);
  try {
    const r = await fetch(path, { ...init, signal: c.signal, headers: { "content-type": "application/json" } });
    if (!r.ok) throw new Error(`${path} ${r.status}`);
    return (await r.json()) as T;
  } finally { clearTimeout(t); }
}
export const api = {
  ready: () => j<{ status: string; model: string }>("/readyz"),
  summary: () => j<Summary>("/api/summary"),
  examples: () => j<{ text: string; note: string }[]>("/api/examples"),
  stats: () => j<{ requests: number; p50_ms: number | null; p99_ms: number | null; avg_batch: number | null; uptime_s: number }>("/api/stats"),
  classify: (text: string) => j<Classify>("/v1/classify", { method: "POST", body: JSON.stringify({ text }) }, 20_000),
  explain: (text: string) => j<Explain>("/v1/explain", { method: "POST", body: JSON.stringify({ text }) }, 20_000),
};
export const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x: number) => x.toFixed(3);
export const ms = (x: number) => (x < 1 ? `${x.toFixed(2)} ms` : x < 10 ? `${x.toFixed(1)} ms` : `${Math.round(x)} ms`);
export const mb = (x: number) => (x >= 100 ? `${Math.round(x)} MB` : `${x.toFixed(1)} MB`);
export const k = (x: number) => (x >= 1e6 ? `${(x / 1e6).toFixed(0)}M` : x >= 1e3 ? `${Math.round(x / 1e3)}k` : String(x));
