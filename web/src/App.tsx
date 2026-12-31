import { useEffect, useState, type ReactNode } from "react";
import { api, type Health } from "./api";
import { Activity, Cpu, Drop, Info, List, Menu, Moon, Scan, Shield, Sun } from "./components/Icons";
import { ToastProvider } from "./components/ui";
import About from "./pages/About";
import History from "./pages/History";
import Inspect from "./pages/Inspect";
import Models from "./pages/Models";
import Monitoring from "./pages/Monitoring";
import { COURSE, TEAM } from "./team";

type Page = "inspect" | "models" | "history" | "monitoring" | "about";
type Theme = "blue" | "dark" | "light";

const PAGES: { id: Page; label: string; title: string; icon: ReactNode }[] = [
  { id: "inspect", label: "Inspect", title: "Inspect a board", icon: <Scan /> },
  { id: "models", label: "Models", title: "Compare models", icon: <Cpu /> },
  { id: "history", label: "History", title: "Inspection history", icon: <List /> },
  { id: "monitoring", label: "Monitoring", title: "Monitoring", icon: <Activity /> },
  { id: "about", label: "About & team", title: "About VisionGuard", icon: <Info /> },
];
const THEMES: { id: Theme; label: string; icon: ReactNode }[] = [
  { id: "blue", label: "Blue", icon: <Drop size={14} /> },
  { id: "dark", label: "Dark", icon: <Moon size={14} /> },
  { id: "light", label: "Light", icon: <Sun size={14} /> },
];

const pageFromHash = (): Page => {
  const h = window.location.hash.replace("#/", "") as Page;
  return PAGES.some((p) => p.id === h) ? h : "inspect";
};

export default function App() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [theme, setTheme] = useState<Theme>(() => (document.documentElement.dataset.theme as Theme) || "blue");
  const [health, setHealth] = useState<Health | null>(null);
  const [down, setDown] = useState(false);
  const [menu, setMenu] = useState(false);

  useEffect(() => {
    const on = () => setPage(pageFromHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("vg-theme", theme); } catch { /* storage blocked */ }
  }, [theme]);

  useEffect(() => {
    let alive = true;
    const ping = () => api.health().then((h) => { if (alive) { setHealth(h); setDown(false); } }).catch(() => alive && setDown(true));
    ping();
    const t = setInterval(ping, 15000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  const current = PAGES.find((p) => p.id === page)!;
  const go = (p: Page) => { window.location.hash = `/${p}`; setMenu(false); };

  return (
    <ToastProvider>
      <div className="app">
        <aside className={`sidebar ${menu ? "open" : ""}`}>
          <div className="brand">
            <div className="brand-logo"><Shield size={20} /></div>
            <div><div className="brand-name">VisionGuard AI</div><div className="brand-sub">PCB defect inspection</div></div>
          </div>
          <nav aria-label="Main">
            {PAGES.map((p) => (
              <button key={p.id} className={`nav-item ${page === p.id ? "active" : ""}`} onClick={() => go(p.id)}
                aria-current={page === p.id ? "page" : undefined}>
                {p.icon}<span>{p.label}</span>
              </button>
            ))}
          </nav>
          <div className="sidebar-foot">
            <div style={{ fontWeight: 600, color: "var(--text)", marginBottom: 4 }}>Team</div>
            {TEAM.map((t) => <div key={t.id}>{t.name}</div>)}
          </div>
        </aside>

        <div className="main">
          <header className="topbar">
            <button className="btn menu-btn" onClick={() => setMenu(!menu)} aria-label="Open menu"><Menu size={18} /></button>
            <h1>{current.title}</h1>
            <div className="spacer" />
            <span className="status" title={down ? "API not reachable" : "API online"}>
              <span className={`dot ${down ? "down" : health ? "ok" : ""}`} />
              <span className="status-text">{down ? "API offline" : health ? <>Model <b>{health.model_version}</b></> : "Connecting…"}</span>
            </span>
            <div className="segmented" role="radiogroup" aria-label="Theme">
              {THEMES.map((t) => (
                <button key={t.id} className={theme === t.id ? "on" : ""} onClick={() => setTheme(t.id)} role="radio" aria-checked={theme === t.id} title={`${t.label} theme`}>
                  {t.icon}<span className="status-text">{t.label}</span>
                </button>
              ))}
            </div>
          </header>

          <main className="content" key={page}>
            {down && !health && (
              <div className="note warn" style={{ marginBottom: 20 }}>
                The inspection service is not reachable. Start the API (<code>docker compose up</code> or
                <code> uvicorn src.service.api:app --port 8000</code>); this page reconnects automatically.
              </div>
            )}
            {page === "inspect" && <Inspect products={health?.products ?? ["pcb1"]} />}
            {page === "models" && <Models />}
            {page === "history" && <History />}
            {page === "monitoring" && <Monitoring />}
            {page === "about" && <About />}
          </main>

          <footer className="footer">
            <span>VisionGuard AI · {COURSE}</span>
            <span>Decision support only — REFER boards need a human · Data: VisA (CC BY 4.0)</span>
          </footer>
        </div>
      </div>
    </ToastProvider>
  );
}
