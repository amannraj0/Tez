import { motion } from "motion/react";
import { type Label, type Summary, f1, mb, ms } from "../lib/api";
import { Head, REPO } from "./Shell";

export function Load({ s }: { s: Summary }) {
  const lt = s.loadtest;
  if (!lt || lt.runs.length < 2) return null;
  const [off, on] = lt.runs;
  const rows: [string, number, number, (x: number) => string, boolean][] = [
    ["Requests per second", off.rps, on.rps, (x) => x.toFixed(0), true],
    ["p50 latency", off.p50_ms, on.p50_ms, (x) => `${x} ms`, false],
    ["p99 latency", off.p99_ms, on.p99_ms, (x) => `${x} ms`, false],
  ];
  return (
    <section className="border-y border-line bg-card py-24">
      <div className="mx-auto grid max-w-[1220px] gap-10 px-5 sm:px-8 lg:grid-cols-[0.9fr_1.1fr]">
        <Head kicker="Under load" title={on.rps >= off.rps ? "Many users at once: batch them." : "Many users at once: batching measured, not assumed."}>
          {lt.tool} sends {on.users} users' requests as fast as possible for {on.seconds} s at a {on.cpus}-CPU container. With dynamic batching, requests that arrive within 4 ms are scored together in one model call
          (on average {on.avg_batch ?? "–"} at a time), sorted by length into small chunks so short sentences are not padded to the longest one.
          {on.rps >= off.rps
            ? ` Throughput goes up ${(on.rps / off.rps).toFixed(2)}×.`
            : " On this small CPU, separate concurrent calls still win: each one already keeps the cores busy, so batching mostly adds waiting. The switch is one setting (TEZ_MAX_BATCH)."}
        </Head>
        <div className="space-y-6 self-center">
          {rows.map(([name, a, b, fmt, higher]) => {
            const max = Math.max(a, b);
            const better = higher ? b > a : b < a;
            return (
              <div key={name}>
                <div className="mb-2 flex justify-between text-[15px]"><span className="font-semibold">{name}</span><span className={better ? "text-pos" : "text-neg"}>{(b / a).toFixed(2)}× with batching</span></div>
                {[["One at a time", a, "bg-ink/30"], ["Dynamic batching", b, "bg-ink"]].map(([l, x, c]) => (
                  <div key={l as string} className="mb-1.5 grid grid-cols-[9rem_1fr_5rem] items-center gap-3 text-[14px]">
                    <span className="text-muted">{l}</span>
                    <div className="h-3 rounded-full bg-paper"><motion.div className={`h-full rounded-full ${c}`} initial={{ width: 0 }} whileInView={{ width: `${((x as number) / max) * 100}%` }} viewport={{ once: true }} transition={{ duration: 1 }} /></div>
                    <span className="tabular text-right">{fmt(x as number)}</span>
                  </div>
                ))}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}

export function LLM({ s }: { s: Summary }) {
  const llm = s.llm;
  if (!llm) return null;
  const prod = s.benchmark.variants.find((v) => v.name === s.production.variant)!;
  const cores = s.benchmark.settings.threads[1];
  const prodCpuH = (1e6 / prod.throughput_all_cores / 3600) * cores;
  const cards: [string, string, string, string][] = [
    ["Test macro-F1", f1(llm.test.macro_f1), f1(prod.quality.macro_f1), "higher is better"],
    ["One sentence (p50)", ms(llm.latency_all_cores.p50_ms), ms(prod.latency_all_cores.p50_ms), `${cores} threads`],
    ["Model size", mb(llm.size_mb_fp32), mb(prod.size_mb), "on disk"],
    ["CPU-hours per million sentences", llm.cpu_hours_per_million.toFixed(1), prodCpuH.toFixed(2), "batch 32"],
  ];
  return (
    <section className="py-28">
      <div className="mx-auto max-w-[1220px] px-5 sm:px-8">
        <Head kicker="Stretch goal: would an LLM do better?" title="A 0.5B-parameter LLM vs the small student.">
          Qwen2.5-0.5B, fine-tuned with LoRA on {llm.train_rows.toLocaleString("en")} of the same training examples ({Math.round(llm.train_seconds / 60)} min on CPU), evaluated on the same test set.
        </Head>
        <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {cards.map(([t, a, b, note], i) => (
            <motion.div key={t} initial={{ opacity: 0, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.06 }} className="rounded-3xl bg-card p-5 ring-1 ring-line">
              <div className="text-[14px] font-semibold">{t}</div><div className="text-[12px] text-muted">{note}</div>
              <div className="mt-4 grid grid-cols-2 gap-2">
                <div><div className="num text-[26px]">{a}</div><div className="text-[12px] text-muted">Qwen 0.5B + LoRA</div></div>
                <div><div className="num text-[26px] text-marigold-deep">{b}</div><div className="text-[12px] text-muted">Tez student INT8</div></div>
              </div>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  );
}

const C: Record<Label, string> = { negative: "text-neg", neutral: "text-neu", positive: "text-pos" };

export function Errors({ s }: { s: Summary }) {
  const e = s.errors;
  const groups = ["script", "code-mixing", "length", "emoji"];
  const conf = e.overall.confusion;
  const maxC = Math.max(...conf.flat());
  const L: Label[] = ["negative", "neutral", "positive"];
  return (
    <section id="errors" className="scroll-mt-16 bg-night py-28 text-frost">
      <div className="mx-auto max-w-[1220px] px-5 sm:px-8">
        <Head dark kicker="Error analysis" title="Where it gets things wrong.">
          The production model on {e.overall.n.toLocaleString("en")} test sentences, split by the things that make Indian social-media text hard: script, how much Hindi and English are mixed, length and emoji.
        </Head>
        <div className="mt-12 grid gap-6 lg:grid-cols-[1.3fr_0.7fr]">
          <div className="rounded-3xl bg-night-2 p-6 ring-1 ring-night-line">
            <div className="mb-4 flex flex-wrap items-center gap-4 text-[13px] text-haze"><span className="flex items-center gap-2"><span className="h-2.5 w-5 rounded bg-marigold" />student (INT8)</span><span className="flex items-center gap-2"><span className="h-2.5 w-5 rounded bg-haze/50" />teacher</span><span>macro-F1, n = sentences</span></div>
            {groups.map((g) => (
              <div key={g} className="mb-5">
                <div className="mb-2 text-[14px] font-semibold text-haze">{g[0].toUpperCase() + g.slice(1)}</div>
                {e.slices.filter((x) => x.slice.startsWith(g)).map((x) => (
                  <div key={x.slice} className="mb-2 grid grid-cols-[minmax(0,12rem)_1fr_3.2rem] items-center gap-3 text-[14px]">
                    <span className="truncate" title={x.slice}>{x.slice.split(": ")[1]} <span className="text-haze">({x.n})</span></span>
                    <div className="space-y-1">
                      <div className="h-2.5 rounded-full bg-night"><motion.div className="h-full rounded-full bg-marigold" initial={{ width: 0 }} whileInView={{ width: `${x.macro_f1 * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.9 }} /></div>
                      {x.teacher_macro_f1 != null && <div className="h-1.5 rounded-full bg-night"><div className="h-full rounded-full bg-haze/50" style={{ width: `${x.teacher_macro_f1 * 100}%` }} /></div>}
                    </div>
                    <span className="tabular text-right">{f1(x.macro_f1)}</span>
                  </div>
                ))}
              </div>
            ))}
          </div>
          <div className="space-y-6">
            <div className="rounded-3xl bg-night-2 p-6 ring-1 ring-night-line">
              <div className="mb-3 text-[15px] font-semibold">Confusion matrix</div>
              <table className="w-full text-center text-[13px] tabular">
                <thead><tr><th className="pb-2 text-left font-normal text-haze">true ↓ / predicted →</th>{L.map((l) => <th key={l} className={`pb-2 font-medium ${C[l]}`}>{l.slice(0, 3)}</th>)}</tr></thead>
                <tbody>{conf.map((row, i) => (
                  <tr key={i}><td className={`py-1 text-left ${C[L[i]]}`}>{L[i]}</td>{row.map((v, j) => (
                    <td key={j} className="p-1"><div className="rounded-lg py-2" style={{ background: `color-mix(in oklab, ${i === j ? "var(--color-posd)" : "var(--color-negd)"} ${Math.round((v / maxC) * 70)}%, transparent)` }}>{v}</div></td>
                  ))}</tr>
                ))}</tbody>
              </table>
              {e.confusions[0] && <p className="mt-3 text-[13px] text-haze">The most common mistake is <b className="text-frost">{e.confusions[0].pair}</b> ({e.confusions[0].count} times){e.confusions[1] ? <>, then {e.confusions[1].pair} ({e.confusions[1].count})</> : null}.</p>}
            </div>
            {e.when_they_disagree && (
              <div className="rounded-3xl bg-night-2 p-6 text-[14px] ring-1 ring-night-line">
                <div className="text-[15px] font-semibold">Student vs teacher</div>
                <p className="mt-2 text-haze">They agree on <b className="text-frost">{Math.round((e.teacher_agreement ?? 0) * 100)}%</b> of sentences. Of the {e.when_they_disagree.n} disagreements, the student is right {e.when_they_disagree.student_right} times, the teacher {e.when_they_disagree.teacher_right}, and both are wrong {e.when_they_disagree.both_wrong}.</p>
              </div>
            )}
          </div>
        </div>
        {e.examples.length > 0 && (
          <div className="mt-6 rounded-3xl bg-night-2 p-6 ring-1 ring-night-line">
            <div className="mb-4 text-[15px] font-semibold">Its most confident mistakes <span className="font-normal text-haze">(offensive and political tweets are filtered from this list)</span></div>
            <ul className="grid gap-3 md:grid-cols-2">
              {e.examples.filter((x) => !SKIP.test(x.text)).slice(0, 8).map((x, i) => (
                <li key={i} className="rounded-2xl bg-night p-4 text-[15px]">
                  <p className="leading-snug">"{x.text}"</p>
                  <p className="mt-2 text-[13px] text-haze">labelled <b className={C[x.gold]}>{x.gold}</b>, predicted <b className={C[x.predicted]}>{x.predicted}</b> ({Math.round(x.confidence * 100)}%) · {x.kind}</p>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </section>
  );
}

// keep the showcase neutral: no religious or political figures, no phone numbers
const SKIP = /\b(allah|ram|modi\w*|pm|bjp|congress|rahul|guru|satguru|god|jesus|bhagwan|mandir|masjid|imaan|hindu|muslim)\b|\d{7,}/i;

export function Footer({ s }: { s: Summary | null }) {
  const stack = [["PyTorch + Transformers", "teacher and student training"], ["PEFT (LoRA)", "parameter-efficient fine-tuning"], ["MuRIL", "Google's Indian-language BERT"],
    ["ONNX Runtime", "export, graph fusion, INT8"], ["FastAPI", "API with dynamic batching"], ["Locust", "load testing"], ["GitHub Actions", "the whole pipeline on CPU"], ["React + Motion", "this page"]];
  return (
    <footer className="bg-ink text-frost">
      <div className="mx-auto max-w-[1220px] px-5 py-20 sm:px-8">
        <div className="grid gap-12 lg:grid-cols-[1.2fr_1fr]">
          <div>
            <h2 className="display text-[clamp(2.4rem,5vw,4rem)]">Every number on this page is reproducible.</h2>
            <p className="mt-4 max-w-[560px] text-[17px] leading-relaxed text-haze">The whole pipeline (data, teacher, students, ONNX, INT8, benchmark) runs on free GitHub Actions CPUs from one button. The README explains it from zero.</p>
            <div className="mt-8 flex flex-wrap gap-3">
              <a href={REPO} className="rounded-full bg-marigold px-6 py-3 text-[15px] font-semibold text-ink transition-transform hover:-translate-y-0.5">Open the repository</a>
              <a href="/docs" className="rounded-full px-6 py-3 text-[15px] font-semibold text-frost ring-1 ring-night-line hover:ring-marigold">API reference</a>
            </div>
          </div>
          <div>
            <ul className="grid grid-cols-2 gap-x-6 gap-y-4 text-[15px]">{stack.map(([a, b]) => <li key={a}><div className="font-semibold">{a}</div><div className="text-[13px] text-haze">{b}</div></li>)}</ul>
            {s && <p className="mt-8 text-[13px] leading-relaxed text-haze">Data: SemEval-2020 SentiMix (Hinglish, CC BY 4.0) and AI4Bharat IndicSentiment (Hindi, CC0). Teacher: google/muril-base-cased (Apache-2.0). Built by Aman Raj, BIT Mesra.</p>}
          </div>
        </div>
      </div>
    </footer>
  );
}
