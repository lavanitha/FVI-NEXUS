"""
Global dashboard theme: Streamlit-injected CSS for glassmorphism, typography, and motion.
"""

INJECTED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"]  {
  font-family: 'DM Sans', system-ui, sans-serif;
}

.stApp {
  background:
    radial-gradient(1400px 900px at 8% -8%, rgba(16,185,129,0.22), transparent 58%),
    radial-gradient(1000px 700px at 92% 4%, rgba(59,130,246,0.12), transparent 55%),
    linear-gradient(185deg, #070b14 0%, #030712 55%, #020617 100%);
  color: #e2e8f0;
}

/* Glass panels */
.glass-panel {
  background: rgba(15,23,42,0.55);
  border: 1px solid rgba(148,163,184,0.18);
  border-radius: 18px;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 18px 50px rgba(0,0,0,0.45);
  padding: 1.1rem 1.25rem;
  margin-bottom: 0.75rem;
}

/* Hero */
.hero-wrap {
  padding: 0.5rem 0 0.25rem 0;
  margin-bottom: 0.5rem;
}
.hero-title {
  font-size: clamp(2rem, 4vw, 2.75rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  background: linear-gradient(92deg, #ecfccb, #4ade80, #22d3ee, #a7f3d0);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.hero-sub {
  margin-top: 0.35rem;
  font-size: 1.05rem;
  color: #94a3b8;
  max-width: 52rem;
}
.hero-bar {
  margin-top: 0.85rem;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(52,211,153,0.55), rgba(56,189,248,0.35), transparent);
}

/* Animated KPI strip */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.65rem;
  margin: 0.35rem 0 0.85rem 0;
}
.kpi-card {
  position: relative;
  overflow: hidden;
  border-radius: 16px;
  padding: 0.85rem 0.95rem;
  background: linear-gradient(135deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02));
  border: 1px solid rgba(148,163,184,0.16);
  box-shadow: 0 14px 40px rgba(0,0,0,0.35);
  animation: kpiPulse 4.8s ease-in-out infinite;
}
.kpi-card:nth-child(2) { animation-delay: 0.4s; }
.kpi-card:nth-child(3) { animation-delay: 0.8s; }
.kpi-card:nth-child(4) { animation-delay: 1.2s; }
.kpi-card:nth-child(5) { animation-delay: 1.6s; }
.kpi-card:nth-child(6) { animation-delay: 2.0s; }
@keyframes kpiPulse {
  0%, 100% { box-shadow: 0 14px 40px rgba(0,0,0,0.35), 0 0 0 0 rgba(52,211,153,0); }
  50% { box-shadow: 0 18px 48px rgba(0,0,0,0.45), 0 0 28px rgba(52,211,153,0.12); }
}
.kpi-card::before {
  content: "";
  position: absolute;
  inset: -40% -40% auto auto;
  width: 120px;
  height: 120px;
  background: radial-gradient(circle, rgba(52,211,153,0.18), transparent 65%);
  opacity: 0.9;
  pointer-events: none;
}
.kpi-label {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #86efac;
  opacity: 0.95;
}
.kpi-value {
  margin-top: 0.25rem;
  font-size: 1.35rem;
  font-weight: 700;
  color: #f8fafc;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
}
.kpi-hint {
  margin-top: 0.2rem;
  font-size: 0.72rem;
  color: #94a3b8;
}

/* Streamlit chrome tuning */
div[data-testid="stMetric"] {
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 16px;
  padding: 12px 14px;
  backdrop-filter: blur(10px);
}
section[data-testid="stSidebar"] > div {
  background: linear-gradient(195deg, rgba(15,23,42,0.96), rgba(2,6,23,0.96));
  border-right: 1px solid rgba(51,65,85,0.35);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(90deg, #059669, #10b981, #22d3ee);
  color: white;
  border: 0;
  border-radius: 12px;
  font-weight: 600;
  box-shadow: 0 12px 32px rgba(16,185,129,0.28);
}
.stTabs [data-baseweb="tab-list"] {
  gap: 6px;
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 14px;
  padding: 6px;
  flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 12px;
  font-weight: 600;
}
h1, h2, h3 {
  letter-spacing: -0.02em;
  font-weight: 700;
}
.block-container {
  padding-top: 1.2rem;
  padding-bottom: 3rem;
}
</style>
"""
