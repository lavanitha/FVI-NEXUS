"""
KPI strip rendered via `streamlit.components.v1.html` so markup is never escaped as visible text.
Includes self-contained glassmorphism styles (iframe isolation from Streamlit CSS).
"""

from __future__ import annotations

import html


def kpi_strip_html_document(
    fvi_score: float,
    thermal_stress: float,
    forecast_confidence: float,
    eco_stability: float,
    degradation_zones_pct: float,
    active_regions: int,
) -> str:
    """Full HTML document for `components.html(..., scrolling=False)`."""
    esc = html.escape

    def card(label: str, value: str, hint: str) -> str:
        return (
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value">{esc(value)}</div>'
            f'<div class="kpi-hint">{esc(hint)}</div>'
            f"</div>"
        )

    cards = "".join(
        [
            card("Forest Vitality Score", f"{fvi_score:.1f}", "Composite FVI (0–100)"),
            card("Thermal Stress Index", f"{thermal_stress:.1f}", "Canopy thermal loading"),
            card("Forecast Confidence", f"{forecast_confidence:.0f}%", "Ensemble dispersion prior"),
            card("Ecological Stability", f"{eco_stability:.0f}%", "NDVI coherence index"),
            card("Degradation Zones", f"{degradation_zones_pct:.1f}%", "Moderate–severe AO surface"),
            card("Active AO Theaters", str(active_regions), "Globally monitored regions"),
        ]
    )

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;700&family=JetBrains+Mono:wght@500&display=swap');
html,body{{margin:0;padding:0;background:transparent;font-family:'DM Sans',system-ui,sans-serif;}}
.kpi-grid{{
  display:grid;grid-template-columns:repeat(6,minmax(112px,1fr));gap:10px;padding:6px 2px;width:100%;box-sizing:border-box;
}}
@media(max-width:1100px){{.kpi-grid{{grid-template-columns:repeat(3,minmax(112px,1fr));}}}}
@media(max-width:720px){{.kpi-grid{{grid-template-columns:repeat(2,minmax(112px,1fr));}}}}
.kpi-card{{
  position:relative;overflow:hidden;border-radius:16px;padding:12px 14px;
  background:linear-gradient(145deg,rgba(255,255,255,0.08),rgba(255,255,255,0.02));
  border:1px solid rgba(94,234,212,0.18);
  box-shadow:0 12px 36px rgba(0,0,0,0.45),inset 0 1px 0 rgba(255,255,255,0.06);
  transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease;
}}
.kpi-card:hover{{
  transform:translateY(-3px);
  border-color:rgba(52,211,153,0.55);
  box-shadow:0 18px 48px rgba(0,0,0,0.55),0 0 32px rgba(45,212,191,0.22);
}}
.kpi-card::before{{
  content:"";position:absolute;inset:-50% -50% auto auto;width:140px;height:140px;
  background:radial-gradient(circle,rgba(45,212,191,0.2),transparent 62%);pointer-events:none;
}}
.kpi-label{{font-size:10px;text-transform:uppercase;letter-spacing:.12em;color:#a7f3d0;font-weight:600;}}
.kpi-value{{margin-top:6px;font-size:22px;font-weight:800;color:#f8fafc;font-family:'JetBrains Mono',monospace;}}
.kpi-hint{{margin-top:4px;font-size:10px;color:#94a3b8;line-height:1.35;}}
</style></head><body><div class="kpi-grid">{cards}</div></body></html>"""
