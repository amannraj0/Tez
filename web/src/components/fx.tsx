// Animation primitives built on Motion. Everything respects prefers-reduced-motion
// through <MotionConfig reducedMotion="user"> at the app root.
import { animate, motion, useInView, useMotionValue, useReducedMotion, useScroll, useSpring, useTransform } from "motion/react";
import { type ReactNode, useEffect, useRef, useState } from "react";

export const EASE = [0.22, 1, 0.36, 1] as const;

export function Reveal({ children, delay = 0, y = 22, className }: { children: ReactNode; delay?: number; y?: number; className?: string }) {
  return (
    <motion.div className={className} initial={{ opacity: 0, y, filter: "blur(6px)" }} whileInView={{ opacity: 1, y: 0, filter: "blur(0px)" }} viewport={{ once: true, margin: "-70px" }} transition={{ duration: 0.8, ease: EASE, delay }}>
      {children}
    </motion.div>
  );
}

/** Headline that rises in word by word. */
export function WordReveal({ text, className, delay = 0 }: { text: string; className?: string; delay?: number }) {
  const words = text.split(" ");
  return (
    <span className={className} aria-label={text}>
      {words.map((w, i) => (
        <span key={i} className="inline-block overflow-hidden pb-[0.08em] align-bottom" aria-hidden="true">
          <motion.span className="inline-block" initial={{ y: "105%" }} animate={{ y: 0 }} transition={{ duration: 0.75, ease: EASE, delay: delay + i * 0.055 }}>
            {w}{i < words.length - 1 ? " " : ""}
          </motion.span>
        </span>
      ))}
    </span>
  );
}

export function CountUp({ to, format = (n) => String(Math.round(n)), duration = 1.6 }: { to: number; format?: (n: number) => string; duration?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true });
  const reduce = useReducedMotion();
  const v = useMotionValue(0);
  const text = useTransform(v, format);
  useEffect(() => {
    if (!inView) return;
    if (reduce) { v.set(to); return; }
    const c = animate(v, to, { duration, ease: EASE });
    return () => c.stop();
  }, [inView, to, reduce, v, duration]);
  return <motion.span ref={ref} className="tabular">{text}</motion.span>;
}

/** Card with a light that follows the pointer, and a matching border highlight. */
export function Spotlight({ children, className = "", color = "var(--color-marigold)" }: { children: ReactNode; className?: string; color?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const onMove = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    ref.current!.style.setProperty("--x", `${e.clientX - r.left}px`);
    ref.current!.style.setProperty("--y", `${e.clientY - r.top}px`);
  };
  return (
    <div ref={ref} onPointerMove={onMove} className={`group relative overflow-hidden rounded-2xl border border-line bg-card ${className}`}>
      <div aria-hidden className="pointer-events-none absolute inset-0 opacity-0 transition-opacity duration-300 group-hover:opacity-100" style={{ background: `radial-gradient(380px circle at var(--x) var(--y), color-mix(in oklab, ${color} 13%, transparent), transparent 65%)` }} />
      <div aria-hidden className="pointer-events-none absolute inset-0 rounded-2xl opacity-0 transition-opacity duration-300 group-hover:opacity-100" style={{ padding: 1, background: `radial-gradient(260px circle at var(--x) var(--y), color-mix(in oklab, ${color} 55%, transparent), transparent 70%)`, WebkitMask: "linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0)", WebkitMaskComposite: "xor", maskComposite: "exclude" }} />
      {children}
    </div>
  );
}

/** Thin progress bar at the top of the page. */
export function ScrollProgress() {
  const { scrollYProgress } = useScroll();
  const x = useSpring(scrollYProgress, { stiffness: 140, damping: 30, mass: 0.3 });
  return <motion.div aria-hidden className="fixed inset-x-0 top-0 z-50 h-[2px] origin-left bg-gradient-to-r from-marigold via-[#ffd66b] to-pos" style={{ scaleX: x }} />;
}

/** Button that leans towards the pointer. */
export function Magnetic({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLSpanElement>(null);
  const x = useSpring(0, { stiffness: 250, damping: 18 });
  const y = useSpring(0, { stiffness: 250, damping: 18 });
  return (
    <motion.span ref={ref} className="inline-block" style={{ x, y }}
      onPointerMove={(e) => { const r = ref.current!.getBoundingClientRect(); x.set((e.clientX - r.left - r.width / 2) * 0.18); y.set((e.clientY - r.top - r.height / 2) * 0.25); }}
      onPointerLeave={() => { x.set(0); y.set(0); }}>
      {children}
    </motion.span>
  );
}

/** Types out lines one after another when scrolled into view. */
export function useTypedLines(lines: string[], start: boolean, speed = 18) {
  const reduce = useReducedMotion();
  const [out, setOut] = useState<string[]>(reduce ? lines : []);
  useEffect(() => {
    if (!start || reduce) return;
    let li = 0, ci = 0, t: ReturnType<typeof setTimeout>;
    setOut([]);
    const tick = () => {
      if (li >= lines.length) return;
      ci++;
      const row = li, text = lines[li].slice(0, ci);
      setOut((prev) => { const n = [...prev]; n[row] = text; return n; });
      if (ci >= lines[li].length) { li++; ci = 0; t = setTimeout(tick, 380); } else t = setTimeout(tick, speed);
    };
    t = setTimeout(tick, 300);
    return () => clearTimeout(t);
  }, [start, reduce, lines, speed]);
  return out;
}
