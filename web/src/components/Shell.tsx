import { motion, useMotionValueEvent, useScroll } from "motion/react";
import { useState } from "react";

export const REPO = "https://github.com/amannraj0/Tez";

export function Mark({ className = "h-8 w-8" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <rect width="32" height="32" rx="8" fill="#16143A" />
      <path d="M7 10h18M16 10v13M11 16h10" stroke="#F2A900" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

const LINKS = [["Try it", "#try"], ["Speed-up", "#speed"], ["How", "#how"], ["Benchmark", "#bench"], ["Errors", "#errors"]] as const;

export function Nav({ ready, model }: { ready: string; model?: string }) {
  const { scrollY } = useScroll();
  const [solid, setSolid] = useState(false);
  useMotionValueEvent(scrollY, "change", (y) => setSolid(y > 20));
  return (
    <header className={`fixed inset-x-0 top-0 z-40 transition-all duration-300 ${solid ? "border-b border-line bg-paper/85 backdrop-blur-xl" : "border-b border-transparent"}`}>
      <nav className="mx-auto flex h-16 max-w-[1220px] items-center gap-6 px-5 sm:px-8">
        <a href="#top" className="flex items-center gap-2.5"><Mark /><span className="display-wide text-[22px]">Tez</span><span className="text-[15px] text-muted">तेज़</span></a>
        <div className="ml-4 hidden gap-1 text-[15px] text-ink-2 md:flex">
          {LINKS.map(([l, h]) => <a key={h} href={h} className="rounded-full px-3 py-1.5 transition-colors hover:bg-ink/5 hover:text-ink">{l}</a>)}
        </div>
        <div className="ml-auto flex items-center gap-3">
          <span className="hidden items-center gap-2 rounded-full border border-line bg-card px-3 py-1.5 text-[13px] text-ink-2 sm:flex">
            <span className={`h-2 w-2 rounded-full ${ready === "ready" ? "bg-pos" : ready === "down" ? "bg-neg" : "bg-marigold"}`} />
            {ready === "ready" ? `Live · ${model ?? "INT8 student"}` : ready === "down" ? "API offline" : "Waking the free server…"}
          </span>
          <a href={REPO} className="rounded-full bg-ink px-4 py-2 text-[14px] font-medium text-white transition-transform hover:-translate-y-0.5">GitHub</a>
        </div>
      </nav>
    </header>
  );
}

export function Head({ kicker, title, children, dark = false }: { kicker: string; title: string; children?: React.ReactNode; dark?: boolean }) {
  return (
    <div className="max-w-[760px]">
      <motion.p initial={{ opacity: 0, y: 6 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} className={`mb-3 text-[15px] font-semibold ${dark ? "text-marigold" : "text-marigold-deep"}`}>{kicker}</motion.p>
      <h2 className={`display text-[clamp(2.3rem,4.8vw,3.9rem)] ${dark ? "text-frost" : ""}`}>{title}</h2>
      {children && <div className={`mt-4 text-[18px] leading-relaxed ${dark ? "text-haze" : "text-ink-2"}`}>{children}</div>}
    </div>
  );
}
