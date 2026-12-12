import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { api, type Explain, type Label, ms } from "../lib/api";

const COLOR: Record<Label, string> = { negative: "var(--color-negd)", neutral: "var(--color-neu)", positive: "var(--color-posd)" };
const HINDI: Record<Label, string> = { negative: "नकारात्मक", neutral: "तटस्थ", positive: "सकारात्मक" };
const INTRO = ["Yaar ye movie toh ekdum mast thi, must watch!", "डिलीवरी बहुत देर से आई और पैकेट टूटा हुआ था।", "Kal office jaana hai, meeting 10 baje hai"];

export function LiveDemo({ ready }: { ready: boolean }) {
  const [text, setText] = useState("");
  const [res, setRes] = useState<Explain | null>(null);
  const [examples, setExamples] = useState<{ text: string; note: string }[]>([]);
  const [touched, setTouched] = useState(false);
  const [err, setErr] = useState("");
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  // auto-type a few examples until the visitor takes over
  useEffect(() => {
    if (touched) return;
    let i = 0, c = 0, dead = false, t: ReturnType<typeof setTimeout>;
    const tick = () => {
      if (dead) return;
      const s = INTRO[i % INTRO.length];
      c++;
      setText(s.slice(0, c));
      if (c >= s.length) { c = 0; i++; t = setTimeout(tick, 2600); } else t = setTimeout(tick, 38);
    };
    t = setTimeout(tick, 600);
    return () => { dead = true; clearTimeout(t); };
  }, [touched]);

  useEffect(() => { if (ready) api.examples().then(setExamples).catch(() => undefined); }, [ready]);

  useEffect(() => {
    if (!ready || !text.trim()) return;
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      api.explain(text).then((r) => { setRes(r); setErr(""); }).catch(() => setErr("The server is waking up. Try again in a few seconds."));
    }, touched ? 180 : 60);
  }, [text, ready, touched]);

  const maxImp = Math.max(0.05, ...(res?.words ?? []).map((w) => Math.abs(w.importance)));
  return (
    <div className="relative overflow-hidden rounded-[26px] bg-night text-frost shadow-[0_40px_90px_-40px_rgb(22_20_58/0.8)] ring-1 ring-night-line">
      <div className="flex items-center justify-between border-b border-night-line px-5 py-3 text-[13px] text-haze">
        <span className="flex items-center gap-2"><span className={`h-2 w-2 rounded-full ${ready ? "bg-posd" : "bg-marigold"}`} />{ready ? "Live API · distilled INT8 model" : "Waking the free server (up to a minute)…"}</span>
        {res && <span className="tabular">{ms(res.latency_ms)} for {res.sentences_scored} sentences</span>}
      </div>
      <div className="p-5">
        <label className="text-[13px] text-haze" htmlFor="tez-input">Type Hindi, Hinglish or English</label>
        <textarea id="tez-input" value={text} rows={3} maxLength={500}
          onChange={(e) => { setTouched(true); setText(e.target.value); }} onFocus={() => setTouched(true)}
          className={`mt-2 w-full resize-none rounded-2xl border border-night-line bg-night-2 px-4 py-3 text-[19px] leading-snug text-frost outline-none placeholder:text-haze focus:border-marigold ${touched ? "" : "caret"}`}
          placeholder="Yaar ye phone bahut badhiya hai…" />
        <div className="mt-3 flex flex-wrap gap-2">
          {examples.slice(0, 6).map((e) => (
            <button key={e.text} onClick={() => { setTouched(true); setText(e.text); }} className="rounded-full border border-night-line px-3 py-1 text-[13px] text-haze transition-colors hover:border-marigold hover:text-frost">{e.note}</button>
          ))}
        </div>
      </div>
      <div className="border-t border-night-line bg-night-2/60 p-5">
        {err && <p className="text-[14px] text-marigold">{err}</p>}
        <AnimatePresence mode="wait">
          {res && (
            <motion.div key={res.label} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }} className="flex items-baseline gap-3">
              <span className="display text-[44px]" style={{ color: COLOR[res.label] }}>{res.label}</span>
              <span className="text-[18px] text-haze">{HINDI[res.label]}</span>
              <span className="tabular ml-auto text-[15px] text-haze">{Math.round(res.confidence * 100)}% sure</span>
            </motion.div>
          )}
        </AnimatePresence>
        <div className="mt-3 space-y-2">
          {(["negative", "neutral", "positive"] as Label[]).map((l) => (
            <div key={l} className="grid grid-cols-[5.5rem_1fr_3rem] items-center gap-3 text-[14px]">
              <span className="text-haze">{l}</span>
              <span className="h-2.5 overflow-hidden rounded-full bg-night-3">
                <motion.span className="block h-full rounded-full" style={{ background: COLOR[l] }} initial={false} animate={{ width: `${(res?.scores[l] ?? 0) * 100}%` }} transition={{ type: "spring", stiffness: 150, damping: 22 }} />
              </span>
              <span className="tabular text-right">{res ? Math.round(res.scores[l] * 100) : 0}%</span>
            </div>
          ))}
        </div>
        {res && res.words.length > 0 && (
          <div className="mt-5">
            <div className="mb-2 text-[13px] text-haze">Which words mattered (remove a word, watch the score move):</div>
            <p className="flex flex-wrap gap-1.5 text-[17px] leading-relaxed">
              {res.words.map((w, i) => {
                const a = Math.min(1, Math.abs(w.importance) / maxImp);
                const c = w.importance > 0 ? COLOR[res.label] : "var(--color-haze)";
                return (
                  <motion.span key={`${i}-${w.word}`} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.015 }}
                    title={`importance ${w.importance.toFixed(3)}`}
                    className="rounded-md px-1.5 py-0.5" style={{ background: `color-mix(in oklab, ${c} ${Math.round(a * 55)}%, transparent)` }}>{w.word}</motion.span>
                );
              })}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
