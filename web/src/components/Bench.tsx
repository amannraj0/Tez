import { useState } from "react";
import { type Summary, f1, mb, ms } from "../lib/api";
import { Head } from "./Shell";

export function Bench({ s }: { s: Summary }) {
  const [mode, setMode] = useState<"1" | "all">("1");
  const vs = s.benchmark.variants;
  const maxP99 = Math.max(...vs.map((v) => (mode === "1" ? v.latency_1_thread : v.latency_all_cores).p99_ms));
  const lora = s.teacher_lora;
  return (
    <section id="bench" className="scroll-mt-20 py-28">
      <div className="mx-auto max-w-[1220px] px-5 sm:px-8">
        <Head kicker="The full benchmark" title="Accuracy vs size vs latency, for every variant.">
          One process, one machine, {s.benchmark.settings.warmup} warm-up calls, then {s.benchmark.settings.requests} single-sentence requests using real test sentences.
          Re-run it with <code className="code rounded bg-card px-1.5 ring-1 ring-line">python -m tez.benchmark</code>.
        </Head>
        <div className="mt-8 flex items-center gap-2 text-[14px]">
          <span className="text-muted">CPU threads:</span>
          {(["1", "all"] as const).map((m) => (
            <button key={m} onClick={() => setMode(m)} className={`rounded-full px-3 py-1 font-medium ${mode === m ? "bg-ink text-white" : "bg-card text-ink-2 ring-1 ring-line"}`}>{m === "1" ? "1 thread" : `${s.benchmark.settings.threads[1]} threads`}</button>
          ))}
        </div>
        <div className="mt-5 overflow-x-auto rounded-3xl bg-card ring-1 ring-line">
          <table className="w-full min-w-[920px] text-left text-[14px]">
            <thead className="border-b border-line text-muted">
              <tr>
                <th className="px-5 py-3 font-medium">Variant</th>
                <th className="py-3 text-right font-medium">macro-F1</th>
                <th className="py-3 text-right font-medium">Size</th>
                <th className="py-3 pl-6 font-medium">Latency: p50 · p95 · p99 (dot = p99)</th>
                <th className="py-3 text-right font-medium">Speed-up</th>
                <th className="px-5 py-3 text-right font-medium">Sentences/s (batch 32)</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {vs.map((v) => {
                const l = mode === "1" ? v.latency_1_thread : v.latency_all_cores;
                const prod = v.name === s.production.variant;
                return (
                  <tr key={v.name} className={`border-b border-line last:border-0 ${prod ? "bg-marigold-soft" : ""}`}>
                    <td className="px-5 py-3"><div className="font-medium">{v.label}{prod && <span className="ml-2 rounded-full bg-ink px-2 py-0.5 text-[11px] text-white">production</span>}</div></td>
                    <td className="py-3 text-right">{f1(v.quality.macro_f1)}</td>
                    <td className="py-3 text-right">{mb(v.size_mb)}</td>
                    <td className="py-3 pl-6">
                      <div className="flex items-center gap-3">
                        <div className="relative h-2 w-48 rounded-full bg-paper">
                          <div className="absolute inset-y-0 left-0 rounded-full bg-ink/70" style={{ width: `${(l.p50_ms / maxP99) * 100}%` }} />
                          <div className="absolute inset-y-0 rounded-full bg-ink/25" style={{ left: `${(l.p50_ms / maxP99) * 100}%`, width: `${((l.p95_ms - l.p50_ms) / maxP99) * 100}%` }} />
                          <div className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-marigold-deep" style={{ left: `${(l.p99_ms / maxP99) * 100}%` }} />
                        </div>
                        <span className="whitespace-nowrap text-[13px] text-ink-2">{ms(l.p50_ms)} · {ms(l.p95_ms)} · {ms(l.p99_ms)}</span>
                      </div>
                    </td>
                    <td className="py-3 text-right font-semibold">{(mode === "1" ? v.speedup_vs_first_1_thread : v.speedup_vs_first_all_cores).toFixed(1)}×</td>
                    <td className="px-5 py-3 text-right">{Math.round(mode === "1" ? v.throughput_1_thread : v.throughput_all_cores)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {lora && (
          <div className="mt-6 grid gap-4 rounded-3xl bg-card p-6 ring-1 ring-line md:grid-cols-[1fr_1.4fr]">
            <div>
              <div className="text-[13px] font-semibold text-marigold-deep">Training the teacher: full fine-tune vs LoRA</div>
              <p className="mt-2 text-[15px] leading-relaxed text-ink-2">LoRA (PEFT) trains small adapter matrices instead of the whole network. Here is what that trades, on the same CPU.</p>
            </div>
            <table className="w-full text-[14px] tabular">
              <thead className="text-muted"><tr><th className="pb-2 text-left font-medium" /><th className="pb-2 text-right font-medium">Trained weights</th><th className="pb-2 text-right font-medium">Training time</th><th className="pb-2 text-right font-medium">Test macro-F1</th></tr></thead>
              <tbody>
                {[["Full fine-tune", s.teacher], ["LoRA (r=16)", lora]].map(([n, t]) => {
                  const tm = t as typeof lora;
                  return (
                    <tr key={n as string} className="border-t border-line"><td className="py-2">{n as string}</td><td className="text-right">{(tm.params.trainable / 1e6).toFixed(1)}M ({((tm.params.trainable / tm.params.total) * 100).toFixed(1)}%)</td>
                      <td className="text-right">{Math.round(tm.train_seconds / 60)} min</td><td className="text-right">{f1(tm.test.macro_f1)}</td></tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}
