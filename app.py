# -*- coding: utf-8 -*-
"""Delayed diagnosis simulator (Streamlit). SIMULATED teaching data only."""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import cervical_sim as cs

B, W = cs.BLACK, cs.WHITE
st.set_page_config(page_title="Delayed diagnosis simulator", layout="wide")

st.title("Delayed diagnosis simulator")
st.caption("Cervical cancer, area deprivation (IMD Q1 to Q5) and ethnicity. Black African women are compared with White women.")
st.warning("**Disclaimer.** This is a simulated teaching model. Every person, barrier and probability is invented. "
           "It shows how assumptions turn into risk ratios. It is not evidence about real patients, not a risk "
           "calculator and not medical advice. Anyone with symptoms should contact their GP or NHS 111.")

# ---------------- sidebar controls ----------------
sb = st.sidebar
sb.header("Controls")
view = sb.radio("View", ["Population avatars", "Stratified contingency tables", "Risk ratios (RRk and RRMH)",
                         "What changes if…", "Data and export"])
sb.subheader("Population")
n = sb.select_slider("Population size per group", options=[100, 200, 300, 600, 1000, 2000, 5000], value=600)
seed = sb.number_input("Random seed", value=2026, step=1)
p_dx = sb.slider("Share diagnosed with cervical cancer", 0.05, 0.50, 0.35, 0.01,
                 help="Exaggerated so late-stage cases are countable. Real annual diagnoses are far rarer.")
shift = sb.slider("Change in screening uptake (percentage points)", -30, 20, 0) / 100
sb.subheader("Switch factors on or off")
dep = sb.toggle("Area deprivation (IMD gradient)", True,
                help="Off: every quintile gets the Q5 screening uptake and late-stage risk, for both groups.")
lang = sb.toggle("Language / communication barrier (Black African women)", True)
sym = sb.toggle("Symptom recognition / stigma barrier (Black African women)", True)
ix = sb.toggle("Deprivation hits Black African women harder (assumed interaction)", True)
sb.caption("Deprivation lowers screening uptake and raises late-stage risk. Language and symptom or stigma barriers raise "
           "late-stage risk. Effect sizes are made up so the controls do something.")


@st.cache_data(show_spinner="Simulating…")
def run(n, seed, p_dx, shift, dep, lang, sym, ix):
    P = cs.scenario_params(cs.DEFAULTS, dep, lang, sym, ix, shift, p_dx)
    return cs.simulate(P, seed=int(seed), n_per_group=n)


df = run(n, seed, p_dx, shift, dep, lang, sym, ix)
S = cs.summary(df)

# ---------------- warnings ----------------
def warnings_list():
    w = []
    if n < 1000:
        w.append(f"Population per group is {n:,}. With so few late-stage cases, risk ratios swing widely.")
    for g in (B, W):
        a, n1, c, n0 = S["cells"][g]; r = S["rr"][g]
        if a < 5 or c < 5:
            w.append(f"{g}: only {a} late-stage cases in IMD Q1 and {c} in Q5 (fewer than 5 makes the ratio unstable).")
        elif r[1] <= 1 <= r[2]:
            w.append(f"{g}: the 95% CI includes 1, so this simulated gradient could be chance.")
    q = S["q"]
    if ix and not np.isnan(q[2]) and q[2] >= 0.05:
        w.append(f"Heterogeneity test p = {q[2]:.2f}: the built-in interaction is not detected at this size. "
                 "Not significant does not mean absent.")
    return w

for msg in warnings_list():
    st.warning(msg, icon="⚠️")

# ---------------- views ----------------
COL = {"Screened & negative": "#8fb8ad", "Screened & early diagnosis": "#1f8a70", "Not screened & early diagnosis": "#4c7bd9",
       "Delayed (late-stage) diagnosis": "#d0432f", "No diagnosis observed": "#b9b4c4"}
SKIN = {B: "#6f4530", W: "#eac3a4"}

def avatar(r, dim):
    bar = '<rect x="3" y="27" width="16" height="3" fill="#222"/>' if r.imd_quintile == 1 else ""
    dot = '<circle cx="11" cy="19" r="2.5" fill="#fff"/>' if "Language" in r.active_barriers else ""
    tip = f"{r.group} {r.patient_id}: IMD Q{r.imd_quintile}; {r.outcome}"
    return (f'<svg viewBox="0 0 22 30" width="22" height="30" style="opacity:{.14 if dim else 1}"><title>{tip}</title>'
            f'<path d="M3 25v-7c0-4 3-6 8-6s8 2 8 6v7z" fill="{COL[r.outcome]}"/>'
            f'<circle cx="11" cy="7" r="5.5" fill="{SKIN[r.group]}"/>{bar}{dot}</svg>')

if view == "Population avatars":
    st.subheader("Population avatars")
    st.markdown(" ".join(f'<span style="display:inline-block;margin-right:14px"><span style="display:inline-block;width:11px;height:11px;'
                         f'border-radius:3px;background:{c};margin-right:5px"></span>{k}</span>' for k, c in COL.items()),
                unsafe_allow_html=True)
    st.caption("Head colour shows ethnicity. A bar underneath means IMD Q1; a white dot means a language barrier. Hover for details.")
    c1, c2 = st.columns(2)
    flt = c1.selectbox("Highlight", ["Everyone", "IMD Q1", "IMD Q5", "Language barrier", "Symptom / stigma barrier",
                                     "Delayed diagnoses", "Screened and negative", "Screened and diagnosed"])
    show = c2.slider("Avatars shown per group", 50, min(500, n), min(200, n), 10)
    def on(r):
        return {"Everyone": True, "IMD Q1": r.imd_quintile == 1, "IMD Q5": r.imd_quintile == 5,
                "Language barrier": "Language" in r.active_barriers, "Symptom / stigma barrier": "Symptom" in r.active_barriers,
                "Delayed diagnoses": r.late_stage_diagnosis, "Screened and negative": r.outcome == "Screened & negative",
                "Screened and diagnosed": r.diagnosis_in_period and r.screened_in_period}[flt]
    cols = st.columns(2)
    for col, g, title in [(cols[0], B, "Black African women"), (cols[1], W, "White women (comparison)")]:
        col.markdown(f"**{title}**")
        sub = df[df.group == g].head(show)
        col.markdown('<div style="display:flex;flex-wrap:wrap;gap:2px">' + "".join(avatar(r, not on(r)) for r in sub.itertuples()) + "</div>",
                     unsafe_allow_html=True)
    st.caption(f"Showing the first {show} of {n:,} women in each group. Tables and ratios use all of them.")
    ct = pd.crosstab(df.outcome, df.group)[[B, W]]
    ct_pct = (ct / ct.sum() * 100).round(1)
    st.dataframe(ct.astype(str) + " (" + ct_pct.astype(str) + "%)", width="stretch")

elif view == "Stratified contingency tables":
    st.subheader("Stratified 2×2 tables: IMD Q1 (exposed) vs Q5 (comparator)")
    st.caption("Diagnosed cases only. Late stage = FIGO III–IV; early stage = FIGO I–II.")
    c1, c2, c3 = st.columns(3)
    for col, g, t in [(c1, B, "Black African women"), (c2, W, "White women"), (c3, None, "Both groups combined (crude)")]:
        col.markdown(f"**{t}**")
        col.dataframe(cs.two_by_two(df, g), width="stretch")
    st.markdown("**Late-stage cases / diagnosed, by IMD quintile and group**")
    dx = df[df.diagnosis_in_period]
    t = dx.groupby(["imd_quintile", "group"]).late_stage_diagnosis.agg(["sum", "count"]).unstack("group")
    out = pd.DataFrame({g: t["sum"][g].astype(int).astype(str) + "/" + t["count"][g].astype(int).astype(str) for g in (B, W)})
    out.index = [f"Q{i}" for i in out.index]
    st.dataframe(out, width="stretch")

elif view == "Risk ratios (RRk and RRMH)":
    st.subheader("Risk ratios, IMD Q1 vs Q5, among diagnosed cases")
    m = st.columns(4)
    for col, g in [(m[0], B), (m[1], W)]:
        r = S["rr"][g]; col.metric(f"RR_k, {g}", "too few" if np.isnan(r[0]) else f"{r[0]:.2f}",
                                   help=None if np.isnan(r[0]) else f"95% CI {r[1]:.2f} to {r[2]:.2f}")
        col.caption("" if np.isnan(r[0]) else f"95% CI {r[1]:.2f} to {r[2]:.2f}")
    mh = S["mh"]; m[2].metric("RR_MH (pooled)", "-" if np.isnan(mh[0]) else f"{mh[0]:.2f}")
    m[2].caption("" if np.isnan(mh[0]) else f"95% CI {mh[1]:.2f} to {mh[2]:.2f}")
    q = S["q"]; m[3].metric("Cochran's Q (df 1)", "-" if np.isnan(q[0]) else f"{q[0]:.2f}")
    m[3].caption("" if np.isnan(q[2]) else f"p = {q[2]:.2f}")
    cr = S["crude"]
    st.caption(f"Crude RR (both groups combined): {cs.fmt_rr(cr)}. Diagnosed cases: {S['n_dx']:,}; late-stage share {S['late_share']:.1%}.")
    if not np.isnan(mh[0]):
        with st.expander("Hand check of RR_MH"):
            st.write(f"Numerator = sum of a·n0/n = {mh[3]:.2f}. Denominator = sum of c·n1/n = {mh[4]:.2f}. "
                     f"RR_MH = {mh[3]:.2f} / {mh[4]:.2f} = {mh[3]/mh[4]:.3f}.")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    items = [(B, S["rr"][B]), (W, S["rr"][W]), ("Mantel–Haenszel pooled", mh[:3])]
    for i, (lab, e) in enumerate(items):
        if not np.isnan(e[0]):
            ax.plot([e[1], e[2]], [i, i], lw=3); ax.plot(e[0], i, "o")
    ax.axvline(1, ls="--", c="grey"); ax.set_xscale("log"); ax.set_yticks(range(3)); ax.set_yticklabels([x[0] for x in items])
    ax.set_xlabel("Risk ratio, IMD Q1 vs Q5 (95% CI), SIMULATED"); fig.tight_layout()
    st.pyplot(fig)
    st.markdown("**Table 1: all quintiles against Q5**")
    tq = cs.quintile_table(df); st.dataframe(tq, width="stretch", hide_index=True)
    st.download_button("Download Table 1 (CSV)", tq.to_csv(index=False), "imd_quintile_rr_table_SIMULATED.csv", "text/csv")
    st.markdown("**Population size vs precision**")
    st.caption("Each size is a fresh simulation with the other settings left at their defaults, so it shows how confidence intervals narrow.")
    @st.cache_data(show_spinner="Simulating several sizes…")
    def prec(seed): return cs.precision_table(cs.DEFAULTS, int(seed))
    pt = prec(seed)
    fig2, ax2 = plt.subplots(figsize=(7, 3))
    for g, off, c in [(B, -0.03, "#6b2d8f"), (W, 0.03, "#8a8497")]:
        d = pt[pt.group == g].dropna()
        x = np.log10(d.n_per_group) + off
        ax2.errorbar(x, d.RR, yerr=[d.RR - d.lo, d.hi - d.RR], fmt="o-", color=c, label=g, capsize=3)
    ax2.axhline(1, ls="--", c="grey"); ax2.set_xticks(np.log10(sorted(pt.n_per_group.unique())))
    ax2.set_xticklabels([f"{v:,}" for v in sorted(pt.n_per_group.unique())]); ax2.set_yscale("log")
    ax2.set_xlabel("Population per group"); ax2.set_ylabel("RR Q1 vs Q5"); ax2.legend(); fig2.tight_layout()
    st.pyplot(fig2)

elif view == "What changes if…":
    st.subheader("What changes if…")
    st.caption("Each row switches one thing off from your current settings, using the same seed. These are random samples, so small "
               "differences can be noise. Ratio = late-stage share in Black African women divided by White women (1.00 = no gap).")
    cur = dict(dep=dep, lang=lang, sym=sym, ix=ix)
    defs = [("Current settings", {}), ("Remove the deprivation gradient", dict(dep=False)), ("Remove language barriers", dict(lang=False)),
            ("Remove symptom / stigma barriers", dict(sym=False)), ("Remove the built-in interaction", dict(ix=False)),
            ("Remove all of the above", dict(dep=False, lang=False, sym=False, ix=False))]
    rows, base_ratio = [], None
    for name, ch in defs:
        k = {**cur, **ch}; d = run(n, seed, p_dx, shift, k["dep"], k["lang"], k["sym"], k["ix"]); s = cs.summary(d); ls = cs.late_share_by_group(d)
        ratio = ls[B] / ls[W] if ls[W] else np.nan; base_ratio = ratio if base_ratio is None else base_ratio
        rows.append({"If we…": name, "Black African late %": f"{ls[B]:.1%}", "White late %": f"{ls[W]:.1%}", "Ratio": round(ratio, 2),
                     "Change in ratio": "-" if name == "Current settings" else f"{ratio - base_ratio:+.2f}",
                     "RR Q1 vs Q5, Black African": cs.fmt_rr(s["rr"][B]), "RR Q1 vs Q5, White": cs.fmt_rr(s["rr"][W]),
                     "RR_MH": cs.fmt_rr(s["mh"][:3])})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

else:
    st.subheader("Data and export")
    st.caption("Same columns as the uploaded POPH68201 file. With default settings (600 per group, seed 2026) this equals synthetic_cervical_1200.csv.")
    st.download_button("Download simulated CSV", df.to_csv(index=False), "synthetic_cervical_SIMULATED.csv", "text/csv")
    st.dataframe(df, width="stretch", hide_index=True)

st.divider()
st.caption("Simulated teaching model. Not real data, not medical advice. Women are used as a simplification of women and people "
           "with a cervix. The Black African group is one broad stratum and hides differences within it.")
