import { motion } from "motion/react";
import { type Summary, f1, k } from "../lib/api";
import { Head } from "./Shell";

export function How({ s }: { s: Summary }) {
  const prod = s.students.find((x) => x.name === s.production.model) ?? s.students[0];
  const nokd = s.students.find((x) => x.name === `${prod.name}-nokd`);
  const nT = 12;
  const kept = new Set(prod.layers);
  const v = prod.vocab;
  const tParams = s.teacher.params.total;
  const ordered = [...s.students].filter((x) => !x.name.endsWith("nokd")).sort((a, b) => a.n_layers - b.n_layers);
  return (
    <section id="how" className="relative scroll-mt-16 overflow-hidden bg-night py-28 text-frost">
      <div aria-hidden className="grid-night absolute inset-0" />
      <div className="relative mx-auto max-w-[1220px] px-5 sm:px-8">
        <Head dark kicker="How the student is made" title="Keep what the task needs. Teach the rest.">
          Three ideas shrink the model. Each one is in <code className="code rounded bg-night-2 px-1.5 text-frost">src/tez/distill.py</code>.
        </Head>
        <div className="mt-14 grid gap-6 lg:grid-cols-3">
          <motion.div initial={{ opacity: 0, y: 16 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} className="rounded-3xl bg-night-2 p-6 ring-1 ring-night-line">
            <div className="text-[13px] font-semibold text-marigold">1 · Fewer layers</div>
            <h3 className="display-wide mt-2 text-[24px]">{nT} layers → {prod.n_layers}</h3>
            <p className="mt-2 text-[15px] leading-relaxed text-haze">The student starts as a copy of {prod.n_layers} evenly spaced layers of the fine-tuned teacher (layers {prod.layers.join(", ")}), so it already knows a lot before training.</p>
            <div className="mt-5 flex items-end gap-1.5">
              {Array.from({ length: nT }).map((_, i) => (
                <motion.div key={i} initial={{ height: 8 }} whileInView={{ height: kept.has(i) ? 84 : 34 }} viewport={{ once: true }} transition={{ delay: 0.3 + i * 0.05, type: "spring", stiffness: 120, damping: 16 }}
                  className={`flex-1 rounded-md ${kept.has(i) ? "bg-marigold" : "bg-night-3"}`} title={`layer ${i}`} />
              ))}
            </div>
            <div className="mt-2 flex justify-between text-[12px] text-haze"><span>layer 0</span><span>layer 11</span></div>
          </motion.div>
          <motion.div initial={{ opacity: 0, y: 16 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: 0.1 }} className="rounded-3xl bg-night-2 p-6 ring-1 ring-night-line">
            <div className="text-[13px] font-semibold text-marigold">2 · A smaller vocabulary</div>
            <h3 className="display-wide mt-2 text-[24px]">{k(v.teacher_vocab)} words → {k(v.student_vocab)}</h3>
            <p className="mt-2 text-[15px] leading-relaxed text-haze">MuRIL knows 17 languages, and its word table is most of its size. We keep the pieces our data uses plus every single character, so unseen words are spelled out, never lost.</p>
            <div className="mt-5 space-y-3 text-[14px]">
              {[["Teacher vocabulary", v.teacher_vocab, "bg-night-3"], ["Student vocabulary", v.student_vocab, "bg-marigold"]].map(([l, n, c]) => (
                <div key={l as string}>
                  <div className="flex justify-between"><span className="text-haze">{l}</span><span className="tabular">{(n as number).toLocaleString("en")}</span></div>
                  <div className="mt-1 h-3 rounded-full bg-night"><motion.div className={`h-full rounded-full ${c}`} initial={{ width: 0 }} whileInView={{ width: `${((n as number) / v.teacher_vocab) * 100}%` }} viewport={{ once: true }} transition={{ duration: 1 }} /></div>
                </div>
              ))}
              <p className="text-haze"><b className="text-frost">{Math.round(v.test_tokenization_identical * 100)}%</b> of test sentences are split into exactly the same pieces as before.</p>
            </div>
          </motion.div>
          <motion.div initial={{ opacity: 0, y: 16 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: 0.2 }} className="rounded-3xl bg-night-2 p-6 ring-1 ring-night-line">
            <div className="text-[13px] font-semibold text-marigold">3 · Learn from the teacher</div>
            <h3 className="display-wide mt-2 text-[24px]">Soft labels, not just answers</h3>
            <p className="mt-2 text-[15px] leading-relaxed text-haze">The label says "neutral". The teacher says "70% neutral, 25% positive": that hint of positivity is extra information. The student learns from both (knowledge distillation).</p>
            {nokd && (
              <div className="mt-5 rounded-2xl bg-night p-4 text-[14px]">
                <div className="text-haze">Same {prod.n_layers}-layer student, macro-F1 on test:</div>
                <div className="mt-3 grid grid-cols-2 gap-3">
                  <div><div className="num text-[30px]">{f1(nokd.test.macro_f1)}</div><div className="text-haze">labels only</div></div>
                  <div><div className="num text-[30px] text-marigold">{f1(prod.test.macro_f1)}</div><div className="text-haze">with the teacher</div></div>
                </div>
              </div>
            )}
          </motion.div>
        </div>
        <div className="mt-6 overflow-x-auto rounded-3xl bg-night-2 p-6 ring-1 ring-night-line">
          <div className="mb-4 text-[15px] font-semibold">Every student we trained</div>
          <table className="w-full min-w-[640px] text-left text-[14px]">
            <thead className="text-haze"><tr><th className="pb-2 font-medium">Model</th><th className="pb-2 font-medium">Layers</th><th className="pb-2 text-right font-medium">Parameters</th><th className="pb-2 text-right font-medium">Test macro-F1</th><th className="pb-2 text-right font-medium">CPU training time</th></tr></thead>
            <tbody className="tabular">
              <tr className="border-t border-night-line"><td className="py-2.5">Teacher (MuRIL-base)</td><td>12</td><td className="text-right">{(tParams / 1e6).toFixed(0)}M</td><td className="text-right">{f1(s.teacher.test.macro_f1)}</td><td className="text-right">{Math.round(s.teacher.train_seconds / 60)} min</td></tr>
              {ordered.map((x) => (
                <tr key={x.name} className={`border-t border-night-line ${x.name === prod.name ? "text-marigold" : ""}`}>
                  <td className="py-2.5">Student {x.n_layers}-layer{x.name === prod.name ? " (production)" : ""}</td><td>{x.n_layers}</td>
                  <td className="text-right">{(x.params.total / 1e6).toFixed(0)}M</td><td className="text-right">{f1(x.test.macro_f1)}</td><td className="text-right">{Math.round(x.train_seconds / 60)} min</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
