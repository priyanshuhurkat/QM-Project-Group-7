"""Group 7 · Route Control Tower — Streamlit front end for the cvrp engine.

Uses exactly the same solver and defaults as the CLI (cvrp.solve.solve / DEFAULT_BENCHMARK).
Uploaded files are parsed in memory and kept only in this browser session's state.
"""
from __future__ import annotations

import hashlib
import time

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from cvrp.parser import VRPFormatError, parse_vrp_bytes
from cvrp.solve import DEFAULT_BENCHMARK, Scenario, solve

st.set_page_config(page_title="Group 7 · Route Control Tower", page_icon="🚚", layout="wide")

CSS = """
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg, #0B1F44 0%, #1E40AF 55%, #2563EB 100%);
       color: #fff; padding: 1.3rem 1.6rem; border-radius: 14px; margin-bottom: 1rem;
       box-shadow: 0 6px 20px rgba(37,99,235,.25);}
.hero h1 {color:#fff; font-size: 1.9rem; margin: 0; font-weight: 700; letter-spacing: -.02em;}
.hero p {color: #DBEAFE; margin: .3rem 0 0 0; font-size: .95rem;}
.kpi {background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:16px; height:100%;
      box-shadow:0 4px 14px rgba(15,23,42,.06); display:flex; gap:12px; align-items:flex-start;}
.kpi .ic {flex:0 0 36px; height:36px; border-radius:10px; background:linear-gradient(135deg,#DBEAFE,#EEF2FF);
          display:flex; align-items:center; justify-content:center; font-size:1.05rem;}
.kpi .lbl {font-size:.70rem; text-transform:uppercase; letter-spacing:.08em; color:#64748B; font-weight:600;}
.kpi .val {font-size:1.45rem; font-weight:700; color:#0F172A; line-height:1.2; margin-top:4px; font-variant-numeric: tabular-nums;}
.kpi .sub {font-size:.76rem; color:#64748B; margin-top:4px;}
.kpi .sub.good {color:#15803D;} .kpi .sub.bad {color:#B91C1C;}
.badge {display:inline-flex; align-items:center; gap:6px; padding:4px 12px; border-radius:999px; font-size:.74rem;
        font-weight:700; letter-spacing:.06em; margin-right:8px;}
.card {background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:16px 20px; box-shadow:0 4px 14px rgba(15,23,42,.06); margin-bottom:16px;}
.inst {display:flex; flex-wrap:wrap; gap:8px 24px; font-size:.88rem; color:#334155;}
.inst b {color:#0F172A;}
/* chrome */
#MainMenu, footer, [data-testid="stStatusWidget"], .stDeployButton, [data-testid="stAppDeployButton"] {display:none !important;}
header[data-testid="stHeader"] {background: transparent;}
/* sidebar */
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top: 16px;}
.sb-brand {font-weight:700; font-size:1.05rem; color:#fff; margin: 0 0 4px 0;}
.sb-tag {font-size:.76rem; color:#93C5FD; margin-bottom:16px;}
.sb-label {font-variant: small-caps; text-transform: lowercase; letter-spacing:.08em; font-size:.95rem;
           color:#93C5FD; font-weight:600; margin: 16px 0 8px 0; border-bottom:1px solid rgba(147,197,253,.25); padding-bottom:4px;}
.sb-hint {font-size:.78rem; color:#CBD5E1; background:rgba(37,99,235,.18); border:1px dashed rgba(147,197,253,.5);
          border-radius:10px; padding:8px 12px; margin-top:8px;}
section[data-testid="stSidebar"] button[kind="primary"] {font-weight:700; letter-spacing:.02em; padding: 10px 0;}
section[data-testid="stSidebar"] button:disabled {opacity:.45; cursor:not-allowed;}
.b-ok {background:#DCFCE7; color:#166534; border:1px solid #86EFAC;}
.b-bad {background:#FEE2E2; color:#991B1B; border:1px solid #FCA5A5;}
.b-bench {background:#DBEAFE; color:#1E3A8A; border:1px solid #93C5FD;}
.b-custom {background:#FEF3C7; color:#92400E; border:1px solid #FCD34D;}
.b-scen {background:#FCE7F3; color:#9D174D; border:1px solid #F9A8D4;}
.hero-kicker {font-size:.72rem; letter-spacing:.14em; color:#93C5FD; font-weight:600; margin-bottom:.2rem;}
.feat-grid {display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin: 8px 0 24px 0;}
.feat {background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:20px; box-shadow:0 4px 14px rgba(15,23,42,.06);}
.feat .ic {width:44px; height:44px; border-radius:12px; display:flex; align-items:center; justify-content:center;
           font-size:1.35rem; background:linear-gradient(135deg,#DBEAFE,#EEF2FF); margin-bottom:12px;}
.feat h4 {margin:0 0 6px 0; font-size:1rem; font-weight:700; color:#0F172A;}
.feat p {margin:0; font-size:.86rem; color:#475569; line-height:1.45;}
.steps {display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:16px; margin: 0 0 24px 0;}
.step {display:flex; gap:14px; align-items:flex-start; background:#fff; border:1px solid #E2E8F0; border-radius:14px;
       padding:16px 20px; box-shadow:0 4px 14px rgba(15,23,42,.06); position:relative;}
.step .num {flex:0 0 36px; height:36px; border-radius:999px; background:#2563EB; color:#fff; font-weight:700;
            display:flex; align-items:center; justify-content:center;}
.step h5 {margin:2px 0 4px 0; font-size:.98rem; font-weight:700; color:#0F172A;}
.step p {margin:0; font-size:.84rem; color:#475569;}
.sec-h {display:flex; align-items:center; gap:10px; font-size:1.05rem; font-weight:700; color:#0F172A; margin: 8px 0 12px 0;}
.sec-h::before {content:""; width:4px; height:18px; border-radius:4px; background:#2563EB; display:inline-block;}
.fmt {background:#F1F5F9; border:1px solid #E2E8F0; border-radius:14px; padding:16px 20px; font-size:.86rem; color:#334155;}
.fmt code {background:#E2E8F0; padding:1px 6px; border-radius:6px;}
@media (max-width: 900px) {.feat-grid {grid-template-columns: repeat(2, minmax(0,1fr));} .steps {grid-template-columns: 1fr;}}
[data-testid="stTable"] table {border-collapse:separate; border-spacing:0; width:100%; border:1px solid #E2E8F0;
                              border-radius:14px; overflow:hidden; font-size:.88rem;}
[data-testid="stTable"] th {background:#E0E7FF !important; color:#1E3A8A !important; font-weight:600; text-align:left;}
[data-testid="stTable"] td, [data-testid="stTable"] th {padding:8px 12px !important; border-bottom:1px solid #EEF2F7 !important;}
[data-testid="stTable"] tbody tr:nth-child(even) {background:#F8FAFC;}
.scen-banner {background:#FFF7ED; border:1px dashed #FB923C; border-radius:10px; padding:.6rem .9rem; margin-bottom:.6rem; color:#9A3412;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="hero-kicker">GROUP 7 · OPERATIONS RESEARCH CONSULTING</div>'
    '<h1>Route Control Tower</h1>'
    '<p>Capacitated Vehicle Routing · Decision Support · Group 7</p></div>',
    unsafe_allow_html=True,
)

PALETTE = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B", "#E377C2", "#17BECF",
           "#BCBD22", "#393B79", "#637939", "#8C6D31", "#843C39", "#7B4173", "#3182BD", "#E6550D",
           "#31A354", "#756BB1", "#636363", "#0E7490"]

pio.templates["g7"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, sans-serif", size=12, color="#0F172A"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=PALETTE,
    margin=dict(l=16, r=16, t=40, b=16),
    xaxis=dict(gridcolor="#E9EEF5", zerolinecolor="#E9EEF5", linecolor="#CBD5E1", ticks="", title_font=dict(size=12)),
    yaxis=dict(gridcolor="#E9EEF5", zerolinecolor="#E9EEF5", linecolor="#CBD5E1", ticks="", title_font=dict(size=12)),
    legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor="#E2E8F0", borderwidth=1, font=dict(size=11)),
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(family="Inter, sans-serif", size=12, color="#0F172A")),
    title=dict(font=dict(size=14))))
pio.templates.default = "plotly_white+g7"


def kpi(col, icon, label, value, sub="", tone=""):
    col.markdown(f'<div class="kpi"><div class="ic">{icon}</div><div><div class="lbl">{label}</div>'
                 f'<div class="val">{value}</div><div class="sub {tone}">{sub}</div></div></div>',
                 unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="sec-h">{title}</div>', unsafe_allow_html=True)


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown('<div class="sb-brand">🚚 Route Control Tower</div><div class="sb-tag">CVRP decision support · Group 7</div>'
                '<div class="sb-label">Problem input</div>', unsafe_allow_html=True)
    up = st.file_uploader("Upload a CVRP .vrp file", type=None,
                          help="Standard TSPLIB-style CVRP file (EUC_2D). Any filename is accepted.")
    st.markdown('<div class="sb-label">Run settings</div>', unsafe_allow_html=True)
    time_limit = st.slider("Time limit (s)", 1, 30, int(DEFAULT_BENCHMARK.time_limit))
    seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=DEFAULT_BENCHMARK.seed, step=1)
    is_default = time_limit == DEFAULT_BENCHMARK.time_limit and seed == DEFAULT_BENCHMARK.seed
    st.caption("Default benchmark: original capacity, unlimited homogeneous fleet, integer EUC_2D distance, "
               "30 s, seed 42." + ("" if is_default else " **Current settings differ from the benchmark.**"))
    st.markdown('<div class="sb-label">Run</div>', unsafe_allow_html=True)
    run = st.button("Optimize", type="primary", width="stretch", disabled=up is None)
    if up is None:
        st.markdown('<div class="sb-hint">⬆ Upload a .vrp file to enable <b>Optimize</b>.</div>', unsafe_allow_html=True)

if up is None:
    st.markdown("""
<div class="sec-h">What this tool does</div>
<div class="feat-grid">
 <div class="feat"><div class="ic">⚡</div><h4>Optimize in 30 s</h4>
  <p>Clarke–Wright start, granular local search and ruin-and-recreate deliver a feasible plan within the 30-second budget.</p></div>
 <div class="feat"><div class="ic">🗺️</div><h4>Interactive route map</h4>
  <p>Depot, customers and every vehicle route with visit sequence, load and distance on hover; highlight or animate dispatch.</p></div>
 <div class="feat"><div class="ic">🧪</div><h4>Scenario Lab</h4>
  <p>Change capacity, cap the fleet or vary the time budget and compare what-if plans side by side with the benchmark.</p></div>
 <div class="feat"><div class="ic">✅</div><h4>Independently validated</h4>
  <p>Every plan is re-checked from the input: each customer once, depot start/end, loads within capacity, distance recomputed.</p></div>
</div>
<div class="sec-h">How it works</div>
<div class="steps">
 <div class="step"><div class="num">1</div><div><h5>Upload .vrp</h5><p>Drop a CVRP file in the sidebar. It is read in memory for your session only.</p></div></div>
 <div class="step"><div class="num">2</div><div><h5>Optimize</h5><p>Keep the benchmark defaults (30 s, seed 42) or adjust them, then press <b>Optimize</b>.</p></div></div>
 <div class="step"><div class="num">3</div><div><h5>Explore &amp; compare</h5><p>Review KPIs, routes, vehicle loads and convergence; test scenarios in the Scenario Lab.</p></div></div>
</div>
<div class="fmt"><b>Accepted input.</b> Standard TSPLIB-style CVRP text files (any filename) with <code>EDGE_WEIGHT_TYPE : EUC_2D</code>,
<code>CAPACITY</code>, <code>NODE_COORD_SECTION</code>, <code>DEMAND_SECTION</code> and <code>DEPOT_SECTION</code> (terminated by <code>-1</code>).
Node IDs need not be contiguous and the depot need not be node 1. Distances are integer:
<code>floor(sqrt(dx² + dy²) + 0.5)</code> per edge.</div>
""", unsafe_allow_html=True)
    st.stop()

data = up.getvalue()
key = hashlib.sha256(data).hexdigest()
try:
    inst = parse_vrp_bytes(data, up.name)
except VRPFormatError as e:
    st.error(f"Could not read this file: {e}")
    st.stop()

if st.session_state.get("file_key") != key:
    st.session_state["file_key"] = key
    st.session_state.pop("result", None)
    st.session_state["scenarios"] = []

lb = -(-inst.total_demand // inst.capacity)
st.markdown(f'<div class="card inst"><span>📄 <b>{inst.name}</b></span><span>Customers <b>{inst.n_customers:,}</b></span>'
            f'<span>Capacity <b>{inst.capacity:,}</b></span><span>Total demand <b>{inst.total_demand:,}</b></span>'
            f'<span>Depot ID <b>{inst.depot_id}</b></span><span>Vehicle lower bound <b>{lb}</b></span></div>',
            unsafe_allow_html=True)

if run:
    bar = st.progress(0.0, text="Starting optimisation…")

    def on_progress(p):
        frac = min(1.0, p["elapsed"] / max(1e-9, p["time_limit"]))
        best = p.get("best_distance")
        bar.progress(frac, text=f"{p['elapsed']:.1f} s · iteration {p['iterations']} · best distance "
                               f"{best if best is not None else '—'}")

    res = solve(inst, time_limit=float(time_limit), seed=int(seed), progress_callback=on_progress)
    bar.progress(1.0, text=f"Done in {res.elapsed:.2f} s")
    st.session_state["result"] = res

res = st.session_state.get("result")
if res is None:
    st.stop()

# ---------------- badges + KPIs ----------------
feas_b = ('<span class="badge b-ok">FEASIBLE</span>' if res.feasible
          else '<span class="badge b-bad">NOT FEASIBLE</span>')
mode_b = ('<span class="badge b-bench">BENCHMARK</span>' if res.mode == "benchmark"
          else f'<span class="badge b-custom">{res.mode.upper()}</span>')
st.markdown(feas_b + mode_b + f'<span style="color:#64748B;font-size:.85rem">{res.message}</span>',
            unsafe_allow_html=True)
st.write("")

util = (sum(d["utilization"] for d in res.route_details) / len(res.route_details)) if res.route_details else 0
section("Key results")
c = st.columns(6)
cw_d = res.constructions.get("clarke_wright", {}).get("distance") if res.constructions else None
if res.total_distance is not None and cw_d:
    kpi(c[0], "📏", "Total distance", f"{res.total_distance:,}",
        f"▼ {100 * (cw_d - res.total_distance) / cw_d:.1f}% vs Clarke–Wright {cw_d:,}", "good")
else:
    kpi(c[0], "📏", "Total distance", f"{res.total_distance:,}" if res.total_distance is not None else "—")
gap_v = res.vehicles - res.lower_bound_vehicles
kpi(c[1], "🚚", "Vehicles", f"{res.vehicles}", f"lower bound {res.lower_bound_vehicles}"
    + ("" if gap_v <= 0 else f" · +{gap_v}"), "good" if gap_v <= 0 else "")
kpi(c[2], "📦", "Avg utilization", f"{100 * util:.1f}%", f"capacity {res.capacity:,} per vehicle")
kpi(c[3], "⏱️", "Elapsed time", f"{res.elapsed:.2f} s", f"limit {res.time_limit:g} s · seed {res.seed}",
    "good" if res.elapsed <= res.time_limit else "bad")
kpi(c[4], "🎯", "Time of best", f"{res.time_to_best:.2f} s" if res.time_to_best is not None else "—",
    f"{res.iterations:,} iterations")
kpi(c[5], "✅" if res.validation.get("feasible") else "⚠️", "Validator",
    "PASS" if res.validation.get("feasible") else "FAIL",
    "coverage · depot · loads · distance" if res.validation.get("feasible")
    else "; ".join(res.validation.get("errors", [])[:2]), "good" if res.validation.get("feasible") else "bad")
st.write("")

if not res.routes:
    st.warning(res.message)
    st.stop()

# ---------------- map ----------------
tab_map, tab_tab, tab_conv, tab_lab, tab_meth = st.tabs(["Route map", "Vehicle table", "Convergence", "🧪 Scenario Lab · SCENARIO", "Methodology & compliance"])
idx = inst.id_to_index()
def make_map(highlight=None, frac=1.0):
    """Route map. ``highlight``: set of vehicle numbers drawn at full strength (others fade).
    ``frac`` < 1 draws only the first part of every route (dispatch animation)."""
    fig = go.Figure()
    dmax = max(inst.demands[1:]) or 1
    xs_all = [c[0] for c in inst.coords]
    ys_all = [c[1] for c in inst.coords]
    for k, d in enumerate(res.route_details):
        seq = d["sequence"]
        if frac < 1.0:
            seq = seq[:max(1, int(round(frac * len(seq))))]
        xs = [inst.coords[idx[n]][0] for n in seq]
        ys = [inst.coords[idx[n]][1] for n in seq]
        col = PALETTE[k % len(PALETTE)]
        on = not highlight or d["vehicle"] in highlight
        op = 1.0 if on else 0.12
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=3.6 if (on and highlight) else 2.6),
                                 opacity=op, hoverinfo="skip", legendgroup=f"v{k}", name=f"Vehicle {d['vehicle']}"))
        cust = [n for n in seq if n != inst.depot_id]
        pos = {n: p + 1 for p, n in enumerate(d["sequence"][1:-1])}
        fig.add_trace(go.Scatter(
            x=[inst.coords[idx[n]][0] for n in cust], y=[inst.coords[idx[n]][1] for n in cust],
            mode="markers", legendgroup=f"v{k}", showlegend=False, opacity=op,
            marker=dict(color=col, size=[5 + 7 * inst.demands[idx[n]] / dmax for n in cust],
                        line=dict(color="white", width=0.6)),
            customdata=[[n, inst.demands[idx[n]], d["vehicle"], pos[n], d["customers"], d["load"], d["capacity"],
                         d["distance"]] for n in cust],
            hovertemplate="<b>Customer %{customdata[0]}</b> · demand %{customdata[1]}<br>"
                          "Vehicle %{customdata[2]} · stop %{customdata[3]} of %{customdata[4]}<br>"
                          "Route load %{customdata[5]}/%{customdata[6]} · route distance %{customdata[7]:,}"
                          "<extra></extra>"))
        if frac < 1.0 and len(seq) > 1:
            fig.add_trace(go.Scatter(x=[xs[-1]], y=[ys[-1]], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(symbol="triangle-up", size=12, color=col,
                                                 line=dict(color="#0F172A", width=1))))
    dx, dy = inst.coords[0]
    fig.add_trace(go.Scatter(x=[dx], y=[dy], mode="markers+text", name="Depot", text=["Depot"],
                             textposition="top center", textfont=dict(size=12, color="#0B1F44", family="Inter"),
                             marker=dict(symbol="star", size=24, color="#0B1F44", line=dict(color="#FACC15", width=2)),
                             hovertemplate=f"<b>Depot {inst.depot_id}</b><br>{len(res.route_details)} vehicles start and end here<extra></extra>"))
    pad_x = 0.03 * (max(xs_all) - min(xs_all) or 1)
    pad_y = 0.03 * (max(ys_all) - min(ys_all) or 1)
    fig.update_layout(height=700, margin=dict(l=8, r=8, t=8, b=8), uirevision="map",
                      legend=dict(itemclick="toggleothers", title=dict(text="Vehicles"), font=dict(size=10),
                                  itemsizing="constant", tracegroupgap=0, yanchor="top", y=1, x=1.01),
                      xaxis=dict(visible=False, range=[min(xs_all) - pad_x, max(xs_all) + pad_x]),
                      yaxis=dict(visible=False, scaleanchor="x", scaleratio=1,
                                 range=[min(ys_all) - pad_y, max(ys_all) + pad_y]))
    return fig


with tab_map:
    m1, m2 = st.columns([4, 1])
    vehicles = [d["vehicle"] for d in res.route_details]
    chosen = m1.multiselect("Highlight vehicles (other routes fade)", vehicles, default=[],
                            format_func=lambda v: f"Vehicle {v}")
    m2.write("")
    animate = m2.button("▶ Animate dispatch", width="stretch")
    holder = st.empty()
    hl = set(chosen)
    if animate:
        steps = 30
        for i in range(1, steps + 1):
            holder.plotly_chart(make_map(hl, i / steps), width="stretch", key=f"anim_{i}")
            time.sleep(0.12)
    else:
        holder.plotly_chart(make_map(hl), width="stretch", key="map_static")
    st.caption("Highlight vehicles with the selector, or click a vehicle in the legend to isolate it "
               "(double-click restores). ▶ Animate dispatch draws all routes leaving the depot step by step.")

with tab_tab:
    section("Vehicle schedule")
    df = pd.DataFrame([{
        "Vehicle": d["vehicle"], "Stops": d["customers"],
        "Visit sequence": " → ".join(str(x) for x in d["sequence"]),
        "Load": d["load"], "Capacity": d["capacity"], "Utilization": round(100 * d["utilization"], 1),
        "Distance": d["distance"]} for d in res.route_details])
    st.dataframe(df, width="stretch", hide_index=True, height=min(640, 38 + 35 * len(df)),
                 column_config={
                     "Vehicle": st.column_config.NumberColumn("Vehicle", format="%d", width="small"),
                     "Stops": st.column_config.NumberColumn("Stops", format="%d", width="small"),
                     "Visit sequence": st.column_config.TextColumn("Visit sequence (depot → … → depot)", width="large"),
                     "Load": st.column_config.NumberColumn("Load", format="localized"),
                     "Capacity": st.column_config.NumberColumn("Capacity", format="localized"),
                     "Utilization": st.column_config.ProgressColumn("Utilization", min_value=0, max_value=100,
                                                                    format="%.1f%%", color="#2563EB"),
                     "Distance": st.column_config.NumberColumn("Distance", format="localized")})
    st.download_button("⬇ Download vehicle table (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"{inst.name}_routes.csv", mime="text/csv")

with tab_conv:
    if res.trace:
        tr = pd.DataFrame(res.trace, columns=["elapsed", "best_distance", "objective"])
        tr = pd.concat([tr, pd.DataFrame([{"elapsed": res.elapsed, "best_distance": tr["best_distance"].iloc[-1],
                                           "objective": tr["objective"].iloc[-1]}])])
        cw = res.constructions.get("clarke_wright", {}).get("distance")
        y_lo = min(tr["best_distance"].min(), cw or tr["best_distance"].min())
        y_hi = max(tr["best_distance"].max(), cw or 0)
        pad = 0.08 * max(1, y_hi - y_lo)
        cf = go.Figure(go.Scatter(x=tr["elapsed"], y=tr["best_distance"], mode="lines",
                                  line=dict(shape="hv", color="#2563EB", width=2.5),
                                  fill="tozeroy", fillcolor="rgba(37,99,235,0.12)", name="Best distance",
                                  hovertemplate="%{x:.2f} s · best %{y:,}<extra></extra>"))
        if cw:
            cf.add_hline(y=cw, line_dash="dot", line_color="#94A3B8")
            cf.add_annotation(x=0, y=cw, xanchor="left", yanchor="bottom", showarrow=False,
                              text=f"Clarke–Wright start · {cw:,}", font=dict(size=11, color="#475569"))
        if res.time_to_best is not None and res.total_distance is not None:
            cf.add_trace(go.Scatter(x=[res.time_to_best], y=[res.total_distance], mode="markers",
                                    marker=dict(size=11, color="#16A34A", line=dict(color="#fff", width=2)),
                                    name="Best found", hovertemplate="best %{y:,} at %{x:.2f} s<extra></extra>"))
            cf.add_annotation(x=res.time_to_best, y=res.total_distance, ax=-60, ay=-40, arrowcolor="#16A34A",
                              text=f"Best {res.total_distance:,} at {res.time_to_best:.1f} s",
                              font=dict(size=11, color="#166534"), bgcolor="rgba(255,255,255,.9)")
        cf.update_layout(height=420, showlegend=False, xaxis_title="Elapsed optimisation time (s)",
                         yaxis_title="Best total distance", yaxis=dict(range=[y_lo - pad, y_hi + pad]),
                         xaxis=dict(range=[0, max(res.elapsed, 0.1)]))
        st.plotly_chart(cf, width="stretch")
    names = {"clarke_wright": "Clarke–Wright savings", "sweep": "Sweep", "nearest_neighbour": "Nearest neighbour",
             "clarke_wright_local_search": "Clarke–Wright + local search"}
    cons = pd.DataFrame([{"Method": names.get(k, k), "Distance": v["distance"], "Vehicles": v["vehicles"]}
                         for k, v in res.constructions.items()])
    if res.total_distance is not None:
        cons.loc[len(cons)] = {"Method": "Final plan (ruin-and-recreate)", "Distance": res.total_distance,
                               "Vehicles": res.vehicles}
    section("Construction heuristics vs final plan")
    st.dataframe(cons, hide_index=True, width="stretch",
                 column_config={"Distance": st.column_config.NumberColumn("Total distance", format="localized"),
                                "Vehicles": st.column_config.NumberColumn("Vehicles", format="%d")})


# ---------------- Scenario Lab (separate from the benchmark) ----------------
def _avg_util(r):
    return (sum(d["utilization"] for d in r.route_details) / len(r.route_details)) if r.route_details else None


with tab_lab:
    st.markdown('<div class="scen-banner"><span class="badge b-scen">SCENARIO</span> '
                "What-if runs under changed operating conditions. These results are <b>not benchmark results</b> "
                "and are never mixed with the benchmark run shown in the other tabs.</div>", unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    cap_mult = s1.slider("Capacity multiplier", 0.50, 2.00, 1.00, 0.05,
                         help="Vehicle capacity = floor(original capacity × multiplier).")
    maxv = s2.number_input("Maximum vehicles (0 = unlimited)", min_value=0, max_value=1000, value=0, step=1)
    budget = s3.radio("Time budget", [5, 10, 30], index=1, horizontal=True, format_func=lambda x: f"{x} s")
    new_cap = max(1, int(cap_mult * inst.capacity + 1e-9))
    st.caption(f"Scenario capacity {new_cap} (original {inst.capacity}) · vehicle lower bound "
               f"{-(-inst.total_demand // new_cap)} · seed {int(seed)}")
    if st.button("Run scenario", type="primary"):
        sc = Scenario(capacity_multiplier=float(cap_mult), max_vehicles=int(maxv) if maxv > 0 else None)
        sbar = st.progress(0.0, text="Running scenario…")

        def on_sc(p):
            sbar.progress(min(1.0, p["elapsed"] / p["time_limit"]),
                          text=f"SCENARIO {p['elapsed']:.1f} s · best {p.get('best_distance') or '—'}")

        r = solve(inst, time_limit=float(budget), seed=int(seed), scenario=sc, progress_callback=on_sc)
        sbar.progress(1.0, text=f"Scenario done in {r.elapsed:.2f} s")
        label = f"S{len(st.session_state.setdefault('scenarios', [])) + 1}: cap×{cap_mult:.2f}" + \
                (f", ≤{int(maxv)} veh" if maxv > 0 else "") + f", {budget}s"
        st.session_state["scenarios"].append((label, budget, r))
        if not r.feasible:
            st.warning(r.message)

    rows = [{"Run": f"Base run ({res.mode})", "Type": "BENCHMARK" if res.mode == "benchmark" else res.mode.upper(),
             "Capacity": res.capacity, "Max vehicles": "unlimited", "Time limit (s)": res.time_limit,
             "Status": res.status, "Distance": res.total_distance, "Vehicles": res.vehicles,
             "LB": res.lower_bound_vehicles, "Avg util %": round(100 * _avg_util(res), 1) if _avg_util(res) else None,
             "Δ distance vs base %": 0.0, "Elapsed (s)": round(res.elapsed, 2)}]
    for label, budget_s, r in st.session_state.get("scenarios", []):
        u = _avg_util(r)
        delta = (100 * (r.total_distance - res.total_distance) / res.total_distance
                 if r.total_distance is not None and res.total_distance else None)
        rows.append({"Run": label, "Type": "SCENARIO", "Capacity": r.capacity,
                     "Max vehicles": r.scenario.get("max_vehicles") or "unlimited", "Time limit (s)": budget_s,
                     "Status": r.status, "Distance": r.total_distance, "Vehicles": r.vehicles if r.routes else None,
                     "LB": r.lower_bound_vehicles, "Avg util %": round(100 * u, 1) if u else None,
                     "Δ distance vs base %": None if delta is None else round(delta, 2),
                     "Elapsed (s)": round(r.elapsed, 2)})
    cmp_df = pd.DataFrame(rows)
    section("Comparison against the base run")
    st.dataframe(cmp_df, hide_index=True, width="stretch",
                 column_config={
                     "Capacity": st.column_config.NumberColumn("Capacity", format="localized"),
                     "Distance": st.column_config.NumberColumn("Distance", format="localized"),
                     "Vehicles": st.column_config.NumberColumn("Vehicles", format="%d"),
                     "LB": st.column_config.NumberColumn("Vehicle LB", format="%d"),
                     "Avg util %": st.column_config.ProgressColumn("Avg utilization", min_value=0, max_value=100,
                                                                  format="%.1f%%", color="#2563EB"),
                     "Δ distance vs base %": st.column_config.NumberColumn("Δ distance vs base", format="%+.2f%%"),
                     "Time limit (s)": st.column_config.NumberColumn("Time limit", format="%g s"),
                     "Elapsed (s)": st.column_config.NumberColumn("Elapsed", format="%.2f s")})
    if len(rows) > 1:
        ok = cmp_df[cmp_df["Distance"].notna()]
        colors = ["#1E3A8A" if t != "SCENARIO" else "#DB2777" for t in ok["Type"]]
        bc = go.Figure()
        bc.add_trace(go.Bar(x=ok["Run"], y=ok["Distance"], marker_color=colors, name="Distance",
                            text=ok["Distance"], textposition="outside"))
        bc.add_trace(go.Scatter(x=ok["Run"], y=ok["Vehicles"], yaxis="y2", mode="markers+text",
                                marker=dict(size=12, color="#F59E0B", symbol="diamond"),
                                text=ok["Vehicles"], textposition="top center", name="Vehicles"))
        bc.update_layout(height=420,
                         yaxis=dict(title="Total distance"),
                         yaxis2=dict(title="Vehicles", overlaying="y", side="right", rangemode="tozero"),
                         legend=dict(orientation="h", y=1.08))
        st.plotly_chart(bc, width="stretch")
        st.download_button("Download comparison (CSV)", cmp_df.to_csv(index=False).encode("utf-8"),
                           file_name=f"{inst.name}_scenario_comparison.csv", mime="text/csv")
        if st.button("Clear scenario runs"):
            st.session_state["scenarios"] = []
            st.rerun()


# ---------------- Methodology & compliance ----------------
with tab_meth:
    v = res.validation
    st.markdown("### How the plan is computed")
    st.markdown(
        "1. **Distances** — for every pair of nodes `d = floor(sqrt(dx² + dy²) + 0.5)` (EUC_2D integer edges); "
        "a route's length is the sum of its integer edges **including both depot legs**.\n"
        "2. **Start solution** — parallel **Clarke–Wright savings** (savings vectorised and sorted once). "
        "Sweep and nearest-neighbour plans are also built for comparison.\n"
        "3. **Granular local search** (30 nearest neighbours, O(1) move evaluation with cached loads, capacity "
        "always checked): or-opt of 1–3 customers (incl. relocate), swap, 2-opt within routes, 2-opt* between "
        "routes; first improvement until no move improves.\n"
        "4. **Iterated ruin-and-recreate** — remove 10–40 customers (strings from nearby routes or a small route), "
        "reinsert by cheapest feasible insertion in random order, local search on touched routes; "
        "simulated-annealing acceptance cooling to ~0 at the deadline; the best feasible plan is always kept; "
        "occasionally the smallest route is emptied.\n"
        "5. **Independent validation** — recomputed from the uploaded file only: every customer exactly once, valid "
        "node IDs, every route starts and ends at the depot with no depot inside, loads ≤ capacity, and the reported "
        "distance equals the recomputed integer sum. Nothing is labelled feasible without passing this check.")
    st.markdown("### Default benchmark mode")
    st.table(pd.DataFrame([
        {"Setting": "Capacity", "Value": DEFAULT_BENCHMARK.capacity},
        {"Setting": "Fleet", "Value": DEFAULT_BENCHMARK.fleet},
        {"Setting": "Distance", "Value": DEFAULT_BENCHMARK.distance},
        {"Setting": "Objective", "Value": DEFAULT_BENCHMARK.objective},
        {"Setting": "Extra constraints", "Value": DEFAULT_BENCHMARK.extra_constraints},
        {"Setting": "Time limit", "Value": f"{DEFAULT_BENCHMARK.time_limit:g} s wall-clock (perf_counter, started before distance matrix)"},
        {"Setting": "Seed", "Value": str(DEFAULT_BENCHMARK.seed)},
    ]))
    st.markdown("### This run")
    checks = [
        ("Mode", res.mode.upper()),
        ("Elapsed optimisation time", f"{res.elapsed:.2f} s (limit {res.time_limit:g} s)"),
        ("Best solution found at", f"{res.time_to_best:.2f} s" if res.time_to_best is not None else "—"),
        ("Iterations", str(res.iterations)),
        ("Validator verdict", "PASS" if v.get("feasible") else "FAIL"),
        ("Recomputed distance", str(v.get("total_distance"))),
        ("Missing / duplicate customers", f"{len(v.get('missing_customers', []))} / {len(v.get('duplicate_customers', []))}"),
        ("Max route load", f"{max(v.get('route_loads') or [0])} of capacity {res.capacity}"),
    ]
    st.table(pd.DataFrame(checks, columns=["Check", "Result"]))
    st.markdown("### Compliance notes")
    st.markdown(
        "- All routing logic is the group's own Python code (package `cvrp/`, numpy + standard library only); "
        "no optimisation solvers, routing libraries, external services or precomputed routes.\n"
        "- Uploaded files are parsed **in memory** and kept only in this browser session; no local instance files "
        "are read.\n"
        "- Scenario Lab runs are labelled **SCENARIO** and are never mixed with benchmark results.\n"
        "- If no feasible plan is found within the limit, the app says so — that is *not* a proof of infeasibility.\n"
        "- The same solver and defaults are available offline: "
        "`python -m cvrp.solve file.vrp --time 30 --seed 42 --json out.json`.\n"
        "- With a wall-clock limit, the number of iterations (and hence the result) can vary with machine load; "
        "an identical seed reproduces exactly only under an iteration cap.")
