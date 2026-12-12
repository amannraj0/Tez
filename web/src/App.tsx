import { MotionConfig } from "motion/react";
import { useEffect, useState } from "react";
import { Bench } from "./components/Bench";
import { Errors, Footer, LLM, Load } from "./components/Extra";
import { ScrollProgress } from "./components/fx";
import { Hero } from "./components/Hero";
import { How } from "./components/How";
import { Quant } from "./components/Quant";
import { Nav } from "./components/Shell";
import { Staircase } from "./components/Staircase";
import { api, type Summary } from "./lib/api";

export function App() {
  const [state, setState] = useState<"waking" | "ready" | "down">("waking");
  const [s, setS] = useState<Summary | null>(null);
  const [model, setModel] = useState<string>();
  useEffect(() => {
    let dead = false;
    (async () => {
      for (let i = 0; i < 4 && !dead; i++) {
        try {
          const r = await api.ready();
          if (dead) return;
          setModel(r.model);
          setState("ready");
          setS(await api.summary());
          return;
        } catch { await new Promise((res) => setTimeout(res, 3000)); }
      }
      if (!dead) setState("down");
    })();
    return () => { dead = true; };
  }, []);
  return (
    <MotionConfig reducedMotion="user">
      <ScrollProgress />
      <Nav ready={state} model={model} />
      <main>
        <Hero ready={state === "ready"} s={s} />
        {s && (<><Staircase s={s} /><How s={s} /><Quant s={s} /><Bench s={s} /><Load s={s} /><Errors s={s} /><LLM s={s} /></>)}
        {!s && state !== "down" && <div className="py-32 text-center text-muted">Loading the measurements…</div>}
      </main>
      <Footer s={s} />
    </MotionConfig>
  );
}
