import { motion } from "motion/react";
import { type Summary, f1, mb, ms } from "../lib/api";
import { Head } from "./Shell";

const NICE: Record<string, string> = {
  "fp32_fused": "No quantisation (FP32)",
  "all_s8_perchannel (current)": "INT8 everything",
  "no_embeddings": "INT8, embeddings FP32",
  "no_embeddings_reduce_range": "INT8 7-bit, embeddings FP32",
  "all_reduce_range": "INT8 7-bit everything",
  "u8_weights": "Unsigned INT8 weights",
  "matmul_only_reduce_range": "INT8 plain MatMuls only",
  "reduce_range_keep_ffn_out_fp32": "INT8, FFN outputs FP32 (chosen)",
};

export function Quant({ s }: { s: Summary }) {
  const m = s.production.model;
  const by = Object.fromEntries(s.benchmark.variants.map((v) => [v.name, v]));
  const fp = by[`${m}-onnx`], all = by[`${m}-onnx-int8-all`], mix = by[`${m}-onnx-int8`];
  const study = s.quant_study?.models[`${m}-onnx`];
  const rows = study ? Object.entries(study).filter(([, v]) => "macro_f1" in v).map(([k, v]) => [k, v as { macro_f1: number; p50_ms_1_thread: number; size_mb: number }] as const) : [];
  const lo = rows.length ? Math.min(...rows.map(([, v]) => v.macro_f1)) - 0.02 : 0;
  const hi = rows.length ? Math.max(...rows.map(([, v]) => v.macro_f1)) + 0.005 : 1;
  if (!fp || !all || !mix) return null;
  return (
    <section className="border-b border-line bg-card py-28">
      <div className="mx-auto max-w-[1220px] px-5 sm:px-8">
        <Head kicker="The INT8 trap, and the fix" title="Squeezing every layer to 8 bits cost accuracy. One layer type was to blame.">
          Plain INT8 dropped the student's test macro-F1 from {f1(fp.quality.macro_f1)} to {f1(all.quality.macro_f1)}. A study on the <b>validation</b> set (so the test set stayed untouched)
          tried seven settings. The culprit is the feed-forward output of each layer, where a few huge "outlier" values force one coarse scale onto everything else.
          Keeping just those {s.production.model.replace(/\D/g, "")} matrices in FP32 recovers the accuracy and keeps most of the speed.
        </Head>
        <div className="mt-12 grid gap-6 lg:grid-cols-[1.15fr_0.85fr]">
          {rows.length > 0 && (
            <div className="rounded-3xl bg-paper p-6 ring-1 ring-line">
              <div className="mb-4 text-[15px] font-semibold">Validation macro-F1 for each setting <span className="font-normal text-muted">({s.quant_study!.rows.toLocaleString("en")} sentences)</span></div>
              <ul className="space-y-2.5">
                {rows.map(([k, v], i) => {
                  const chosen = k.startsWith("reduce_range_keep");
                  const base = k === "fp32_fused";
                  return (
                    <li key={k} className="grid grid-cols-[minmax(0,15rem)_1fr_4rem_5.5rem] items-center gap-3 text-[14px]">
                      <span className={`truncate ${chosen ? "font-semibold" : ""}`} title={k}>{NICE[k] ?? k}</span>
                      <div className="h-3.5 rounded-full bg-card">
                        <motion.div className={`h-full rounded-full ${chosen ? "bg-marigold" : base ? "bg-ink" : "bg-ink/30"}`} initial={{ width: 0 }}
                          whileInView={{ width: `${((v.macro_f1 - lo) / (hi - lo)) * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.8, delay: i * 0.05 }} />
                      </div>
                      <span className="tabular text-right font-semibold">{f1(v.macro_f1)}</span>
                      <span className="tabular text-right text-[13px] text-muted">{ms(v.p50_ms_1_thread)}</span>
                    </li>
                  );
                })}
              </ul>
              <p className="mt-4 text-[12.5px] text-muted">Bars start at {f1(lo)} to make the differences visible. Right column: median time for one sentence, one thread.</p>
            </div>
          )}
          <div className="space-y-4">
            {[["FP32 (no quantisation)", fp], ["INT8, every layer", all], ["INT8, FFN outputs FP32 · production", mix]].map(([n, v], i) => {
              const vv = v as typeof fp;
              return (
                <motion.div key={n as string} initial={{ opacity: 0, x: 12 }} whileInView={{ opacity: 1, x: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.08 }}
                  className={`rounded-3xl p-5 ${i === 2 ? "bg-ink text-white" : "bg-paper ring-1 ring-line"}`}>
                  <div className={`text-[14px] font-semibold ${i === 2 ? "text-marigold" : ""}`}>{n as string}</div>
                  <div className="mt-3 grid grid-cols-3 gap-3">
                    <div><div className="num text-[26px]">{f1(vv.quality.macro_f1)}</div><div className={`text-[12px] ${i === 2 ? "text-white/60" : "text-muted"}`}>test macro-F1</div></div>
                    <div><div className="num text-[26px]">{ms(vv.latency_1_thread.p50_ms)}</div><div className={`text-[12px] ${i === 2 ? "text-white/60" : "text-muted"}`}>p50, 1 thread</div></div>
                    <div><div className="num text-[26px]">{mb(vv.size_mb)}</div><div className={`text-[12px] ${i === 2 ? "text-white/60" : "text-muted"}`}>on disk</div></div>
                  </div>
                </motion.div>
              );
            })}
            {mix.batch_consistency && (
              <p className="px-1 text-[13px] leading-relaxed text-muted">
                Dynamic INT8 picks its activation scale per batch, so a sentence's score can move slightly depending on what it is batched with (at most {mix.batch_consistency.max_abs_prob_diff.toFixed(3)} here).
                Its label stayed the same for {(mix.batch_consistency.label_agreement * 100).toFixed(1)}% of {mix.batch_consistency.n} sentences scored alone vs in a batch.
              </p>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
