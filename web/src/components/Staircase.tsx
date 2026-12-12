import { motion } from "motion/react";
import { useState } from "react";
import { type Summary, type Variant, f1, mb, ms } from "../lib/api";
import { Head } from "./Shell";

const STEP_TEXT: Record<string, [string, string]> = {
  teacher: ["The teacher", "MuRIL-base fine-tuned on our data. Accurate, but 12 layers and a 197k-word vocabulary."],
  student: ["Distil", "A student with fewer layers and a trimmed vocabulary learns from the teacher's answers."],
  onnx: ["Export to ONNX", "Same maths in ONNX Runtime, with attention, LayerNorm and GELU fused into single kernels."],
  int8: ["Quantise to INT8", "Most weights stored as 8-bit integers; the outlier-prone feed-forward outputs stay FP32 (see below)."],
};

export function chain(s: Summary): Variant[] {
  const v = s.benchmark.variants;
  const m = s.production.model;
  const by = (n: string) => v.find((x) => x.name === n);
  return [by("teacher"), by(m), by(`${m}-onnx`), by(`${m}-onnx-int8`)].filter(Boolean) as Variant[];
}

export function Staircase({ s }: { s: Summary }) {
  const [mode, setMode] = useState<"1" | "all">("1");
  const steps = chain(s);
  const lat = (v: Variant) => (mode === "1" ? v.latency_1_thread : v.latency_all_cores);
  const max = lat(steps[0]).p50_ms;
  const keys = ["teacher", "student", "onnx", "int8"];
  const cores = s.benchmark.settings.threads[1];
  return (
    <section id="speed" className="scroll-mt-20 py-28">
      <div className="mx-auto max-w-[1220px] px-5 sm:px-8">
        <Head kicker="The speed-up, one step at a time" title="Four steps, each one measured.">
          The time to score one sentence on a CPU (median over {s.benchmark.settings.requests} real test sentences, after warm-up). Each bar is the same task on the same machine.
          Accuracy and size come along, so you can see what each step costs.
        </Head>
        <div className="mt-8 flex items-center gap-2 text-[14px]">
          <span className="text-muted">CPU threads:</span>
          {(["1", "all"] as const).map((m) => (
            <button key={m} onClick={() => setMode(m)} className={`rounded-full px-3 py-1 font-medium transition-colors ${mode === m ? "bg-ink text-white" : "bg-card text-ink-2 ring-1 ring-line hover:ring-ink/30"}`}>
              {m === "1" ? "1 thread (one API worker)" : `${cores} threads`}
            </button>
          ))}
        </div>
        <ol className="mt-8 space-y-4">
          {steps.map((v, i) => {
            const l = lat(v);
            const w = Math.max(1.5, (l.p50_ms / max) * 100);
            const last = i === steps.length - 1;
            const speed = max / l.p50_ms;
            return (
              <motion.li key={v.name} initial={{ opacity: 0, y: 14 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-60px" }} transition={{ delay: i * 0.1 }}
                className={`grid gap-4 rounded-3xl p-5 sm:grid-cols-[15rem_1fr] ${last ? "bg-ink text-white" : "bg-card ring-1 ring-line"}`}>
                <div>
                  <div className={`text-[13px] font-semibold ${last ? "text-marigold" : "text-marigold-deep"}`}>Step {i + 1}{last ? " · in production" : ""}</div>
                  <div className="display-wide mt-1 text-[24px]">{STEP_TEXT[keys[i]][0]}</div>
                  <p className={`mt-1 text-[14px] leading-snug ${last ? "text-white/70" : "text-muted"}`}>{STEP_TEXT[keys[i]][1]}</p>
                </div>
                <div className="flex flex-col justify-center gap-3">
                  <div className="flex items-center gap-4">
                    <div className={`relative h-10 flex-1 overflow-hidden rounded-xl ${last ? "bg-white/10" : "bg-paper"}`}>
                      <motion.div className="absolute inset-y-0 left-0 rounded-xl" style={{ background: last ? "var(--color-marigold)" : "var(--color-ink)", opacity: last ? 1 : 0.85 - i * 0.12 }}
                        initial={{ width: 0 }} whileInView={{ width: `${w}%` }} viewport={{ once: true }} transition={{ duration: 1.1, delay: 0.2 + i * 0.12, ease: [0.22, 1, 0.36, 1] }} key={mode} />
                    </div>
                    <div className="w-28 text-right"><div className="num text-[30px] leading-none">{ms(l.p50_ms)}</div><div className={`text-[12px] ${last ? "text-white/60" : "text-muted"}`}>p99 {ms(l.p99_ms)}</div></div>
                  </div>
                  <div className={`flex flex-wrap gap-x-6 gap-y-1 text-[14px] ${last ? "text-white/80" : "text-ink-2"}`}>
                    <span><b className="tabular">{speed.toFixed(1)}×</b> faster than the teacher</span>
                    <span>macro-F1 <b className="tabular">{f1(v.quality.macro_f1)}</b></span>
                    <span>size <b className="tabular">{mb(v.size_mb)}</b></span>
                    <span>throughput <b className="tabular">{Math.round(mode === "1" ? v.throughput_1_thread : v.throughput_all_cores)}</b> sentences/s</span>
                  </div>
                </div>
              </motion.li>
            );
          })}
        </ol>
        <p className="mt-5 text-[13px] text-muted">Measured on {String(s.benchmark.machine.cpu)} ({s.benchmark.machine.logical_cores} vCPU, GitHub Actions runner), ONNX Runtime {String(s.benchmark.machine.onnxruntime)}, PyTorch {String(s.benchmark.machine.torch)}. Tokenisation is included in every timing.</p>
      </div>
    </section>
  );
}
