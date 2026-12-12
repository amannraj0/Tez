import { motion } from "motion/react";
import type { Summary } from "../lib/api";
import { EASE, WordReveal } from "./fx";
import { LiveDemo } from "./LiveDemo";

export function Hero({ ready, s }: { ready: boolean; s: Summary | null }) {
  const p = s?.production;
  const speed = p ? Math.round(p.speedup_1_thread * 10) / 10 : null;
  return (
    <section id="top" className="relative overflow-hidden pt-32 pb-20">
      <div aria-hidden className="paper-dots absolute inset-0" />
      <div className="relative mx-auto grid max-w-[1220px] gap-12 px-5 sm:px-8 xl:grid-cols-[1fr_1fr] xl:items-center">
        <div id="try" className="scroll-mt-24">
          <div className="relative inline-block">
            <motion.span initial={{ opacity: 0, x: -30 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.9, ease: EASE }}
              className="display block text-[clamp(5.5rem,14vw,10rem)] leading-[0.85] text-ink" lang="hi">तेज़</motion.span>
            <span aria-hidden className="speedlines absolute -left-24 top-[18%] -z-10 h-[64%] w-[150%]" />
          </div>
          <h1 className="display mt-6 text-[clamp(2.4rem,5vw,4.2rem)]">
            <WordReveal text="Hindi and Hinglish sentiment," /> <span className="text-marigold-deep"><WordReveal text={speed ? `${speed}× faster on a CPU.` : "many times faster on a CPU."} delay={0.25} /></span>
          </h1>
          <motion.p initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.5, duration: 0.8, ease: EASE }} className="mt-6 max-w-[560px] text-[19px] leading-relaxed text-ink-2">
            A large Indian-language model (MuRIL) learns the task, then teaches a model a fraction of its size.
            That student is exported to ONNX and squeezed to 8-bit numbers. Every step is measured on the same machine.
          </motion.p>
          {p && (
            <motion.dl initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.7 }} className="mt-9 grid max-w-[560px] grid-cols-3 gap-5 border-t border-line pt-6">
              <div><dd className="num text-[36px]">{speed}×</dd><dt className="text-[14px] text-muted">faster on 1 thread ({p?.speedup_all_cores}× on 4)</dt></div>
              <div><dd className="num text-[36px]">{Math.round(p.size_reduction)}×</dd><dt className="text-[14px] text-muted">smaller ({p.size_mb >= 10 ? Math.round(p.size_mb) : p.size_mb.toFixed(1)} MB)</dt></div>
              <div><dd className="num text-[36px]">{(p.macro_f1 - p.teacher_macro_f1 >= 0 ? "+" : "") + ((p.macro_f1 - p.teacher_macro_f1) * 100).toFixed(1)}</dd><dt className="text-[14px] text-muted">macro-F1 points vs the teacher</dt></div>
            </motion.dl>
          )}
        </div>
        <motion.div initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3, duration: 0.9, ease: EASE }}>
          <LiveDemo ready={ready} />
        </motion.div>
      </div>
    </section>
  );
}
