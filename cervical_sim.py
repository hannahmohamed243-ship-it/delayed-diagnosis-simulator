# -*- coding: utf-8 -*-
"""
SIMULATED DATA ONLY. No real patients. Every probability is a teaching assumption.

Model and statistics used by app.py. With DEFAULTS, seed 2026 and 600 per group,
simulate() reproduces synthetic_cervical_1200.csv exactly.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm


Z = norm.ppf(0.975)
BLACK, WHITE = "Black African women", "White women"

DEFAULTS = dict(
    seed=2026,
    n_per_group=600,
    p_diagnosed=0.35,
    imd_dist={
        BLACK: [.35, .25, .18, .12, .10],
        WHITE: [.18, .20, .21, .21, .20],
    },
    screened_if={
        BLACK: [.54, .58, .62, .65, .68],
        WHITE: [.625, .67, .70, .74, .765],
    },
    lang_prev={BLACK: .35, WHITE: .05},
    sym_prev={BLACK: .25, WHITE: .12},
    late_base={
        WHITE: [.39, .34, .30, .28, .263],
        BLACK: [.50, .42, .34, .29, .25],
    },
    interaction=True,
    f_unscreened=1.95,
    f_lang=1.20,
    f_sym=1.25,
    f_age={"25-49": .88, "50-64": 1.30},
    p_age_50_64=.35,
)


def scenario_params(
    P=DEFAULTS,
    deprivation=True,
    language=True,
    symptom=True,
    interaction=True,
    screen_shift=0.0,
    p_diagnosed=None,
):
    """Return a copy of P with the scenario controls applied."""
    Q = deepcopy(P)
    Q["interaction"] = interaction
    if p_diagnosed is not None:
        Q["p_diagnosed"] = p_diagnosed
    if not deprivation:
        for group in (BLACK, WHITE):
            Q["screened_if"][group] = [Q["screened_if"][group][4]] * 5
            Q["late_base"][group] = [Q["late_base"][group][4]] * 5
    if not language:
        Q["lang_prev"][BLACK] = 0.0
    if not symptom:
        Q["sym_prev"][BLACK] = 0.0
    Q["screened_norm"] = deepcopy(Q["screened_if"])
    if screen_shift:
        Q["screened_if"] = {
            group: [min(.98, max(.02, value + screen_shift)) for value in values]
            for group, values in Q["screened_if"].items()
        }
    return Q


def simulate(P=DEFAULTS, seed=None, n_per_group=None):
    rng = np.random.default_rng(P["seed"] if seed is None else seed)
    n = P["n_per_group"] if n_per_group is None else n_per_group
    mean_age = (
        (1 - P["p_age_50_64"]) * P["f_age"]["25-49"]
        + P["p_age_50_64"] * P["f_age"]["50-64"]
    )
    rows = []
    for group, tag in [(BLACK, "BL"), (WHITE, "WH")]:
        base = (
            np.array(P["late_base"][group])
            if (group == WHITE or P["interaction"])
            else np.array(P["late_base"][WHITE]) * 1.18
        )
        for i in range(n):
            quintile = rng.choice(5, p=P["imd_dist"][group]) + 1
            uptake = P["screened_if"][group][quintile - 1]
            normal_uptake = P.get("screened_norm", P["screened_if"])[group][quintile - 1]
            screened = rng.random() < uptake
            language = rng.random() < P["lang_prev"][group]
            symptom = rng.random() < P["sym_prev"][group]
            older = rng.random() < P["p_age_50_64"]
            age = int(rng.integers(50, 65) if older else rng.integers(25, 50))
            diagnosed = rng.random() < P["p_diagnosed"]
            risk = (
                base[quintile - 1]
                * (1 if screened else P["f_unscreened"])
                / (normal_uptake + (1 - normal_uptake) * P["f_unscreened"])
                * (P["f_lang"] if language else 1)
                * (P["f_sym"] if symptom else 1)
                * P["f_age"]["50-64" if older else "25-49"] / mean_age
            )
            late = diagnosed and (rng.random() < min(risk, .95))
            barriers = [
                barrier
                for barrier, present in [
                    ("High area deprivation (IMD Q1)", quintile == 1),
                    ("Language / communication barrier", language),
                    ("Symptom recognition / stigma barrier", symptom),
                ]
                if present
            ]
            if not diagnosed:
                stage = "No diagnosis observed"
                outcome = "Screened & negative" if screened else "No diagnosis observed"
            elif late:
                stage, outcome = "FIGO III-IV", "Delayed (late-stage) diagnosis"
            else:
                stage = "FIGO I-II"
                outcome = (
                    "Screened & early diagnosis"
                    if screened
                    else "Not screened & early diagnosis"
                )
            rows.append([
                f"{tag}-{i+1:04d}",
                group,
                age,
                int(rng.integers(2018, 2024)),
                quintile,
                "; ".join(barriers) or "None recorded",
                screened,
                diagnosed,
                stage,
                bool(late),
                outcome,
            ])
    return pd.DataFrame(
        rows,
        columns=[
            "patient_id", "group", "age", "year", "imd_quintile",
            "active_barriers", "screened_in_period", "diagnosis_in_period",
            "figo_stage", "late_stage_diagnosis", "outcome",
        ],
    )


def cells(d, q_exp=1, q_ref=5):
    exposed = d[d.imd_quintile == q_exp]
    comparator = d[d.imd_quintile == q_ref]
    return (
        int(exposed.late_stage_diagnosis.sum()),
        len(exposed),
        int(comparator.late_stage_diagnosis.sum()),
        len(comparator),
    )


def rr_ci(a, n1, c, n0):
    if min(a, c) == 0 or min(n1, n0) == 0:
        return np.nan, np.nan, np.nan, np.nan
    rr = (a / n1) / (c / n0)
    se = np.sqrt(1/a - 1/n1 + 1/c - 1/n0)
    return rr, rr*np.exp(-Z*se), rr*np.exp(Z*se), se


def mh_rr(strata):
    num = sum(a*n0/(n1+n0) for a, n1, c, n0 in strata if n1+n0)
    den = sum(c*n1/(n1+n0) for a, n1, c, n0 in strata if n1+n0)
    if not num or not den:
        return np.nan, np.nan, np.nan, num, den
    variance_term = sum(
        (n1*n0*(a+c) - a*c*(n1+n0))/(n1+n0)**2
        for a, n1, c, n0 in strata
        if n1+n0
    )
    rr = num/den
    se = np.sqrt(variance_term/(num*den))
    return rr, rr*np.exp(-Z*se), rr*np.exp(Z*se), num, den


def cochran_q(strata):
    estimates = [rr_ci(*stratum) for stratum in strata]
    if any(np.isnan(estimate[0]) for estimate in estimates):
        return np.nan, len(strata)-1, np.nan
    logs = np.array([np.log(estimate[0]) for estimate in estimates])
    weights = np.array([1/estimate[3]**2 for estimate in estimates])
    q = float((weights*(logs-(weights*logs).sum()/weights.sum())**2).sum())
    return q, len(strata)-1, float(chi2.sf(q, len(strata)-1))


def fmt_rr(result):
    return "too few cases" if np.isnan(result[0]) else f"{result[0]:.2f} ({result[1]:.2f}-{result[2]:.2f})"


def summary(df):
    diagnosed = df[df.diagnosis_in_period]
    stratum_cells = {
        group: cells(diagnosed[diagnosed.group == group])
        for group in (BLACK, WHITE)
    }
    strata = list(stratum_cells.values())
    return {
        "cells": stratum_cells,
        "rr": {group: rr_ci(*count) for group, count in stratum_cells.items()},
        "crude": rr_ci(*cells(diagnosed)),
        "mh": mh_rr(strata),
        "q": cochran_q(strata),
        "late_share": (
            float(diagnosed.late_stage_diagnosis.mean())
            if len(diagnosed)
            else np.nan
        ),
        "n_dx": len(diagnosed),
    }


def two_by_two(df, group=None):
    diagnosed = df[df.diagnosis_in_period]
    if group:
        diagnosed = diagnosed[diagnosed.group == group]
    a, n1, c, n0 = cells(diagnosed)
    return pd.DataFrame(
        {
            "Late (FIGO III-IV)": [a, c],
            "Early (FIGO I-II)": [n1-a, n0-c],
            "Total diagnosed": [n1, n0],
            "Late-stage risk": [
                f"{a/n1:.1%}" if n1 else "-",
                f"{c/n0:.1%}" if n0 else "-",
            ],
        },
        index=["IMD Q1 (exposed)", "IMD Q5 (comparator)"],
    )


def quintile_table(df):
    diagnosed = df[df.diagnosis_in_period]
    totals = {
        group: diagnosed[diagnosed.group == group].groupby("imd_quintile")
        .late_stage_diagnosis.agg(["sum", "count"])
        for group in (BLACK, WHITE)
    }
    rows = []
    for quintile in range(1, 6):
        label = " (most deprived)" if quintile == 1 else " (least deprived)" if quintile == 5 else ""
        row = {"IMD quintile": f"Q{quintile}{label}"}
        strata = []
        for group, short in [(BLACK, "Black African"), (WHITE, "White")]:
            a, n1 = (
                (int(totals[group].loc[quintile, "sum"]), int(totals[group].loc[quintile, "count"]))
                if quintile in totals[group].index
                else (0, 0)
            )
            c, n0 = (
                (int(totals[group].loc[5, "sum"]), int(totals[group].loc[5, "count"]))
                if 5 in totals[group].index
                else (0, 0)
            )
            strata.append((a, n1, c, n0))
            row[f"{short} late-stage / diagnosed"] = f"{a}/{n1}"
            row[f"{short} late-stage risk"] = f"{a/n1:.1%}" if n1 else "-"
            row[f"{short} RR vs Q5 (95% CI)"] = (
                "1.00 (reference)" if quintile == 5 else fmt_rr(rr_ci(a, n1, c, n0))
            )
        if quintile == 5:
            row["Pooled RR_MH vs Q5 (95% CI)"] = "1.00 (reference)"
            row["Heterogeneity (Cochran's Q, df=1)"] = ""
        else:
            row["Pooled RR_MH vs Q5 (95% CI)"] = fmt_rr(mh_rr(strata)[:3])
            q_result = cochran_q(strata)
            row["Heterogeneity (Cochran's Q, df=1)"] = (
                "" if np.isnan(q_result[0])
                else f"Q={q_result[0]:.2f}, p={q_result[2]:.2f}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def late_share_by_group(df):
    diagnosed = df[df.diagnosis_in_period]
    return {
        group: (
            float(diagnosed[diagnosed.group == group].late_stage_diagnosis.mean())
            if (diagnosed.group == group).any()
            else np.nan
        )
        for group in (BLACK, WHITE)
    }


def precision_table(P, seed, sizes=(100, 300, 600, 1500, 5000)):
    rows = []
    for n in sizes:
        result = summary(simulate(P, seed=seed+n, n_per_group=n))
        for group in (BLACK, WHITE):
            rr = result["rr"][group]
            rows.append([
                n, group, rr[0], rr[1], rr[2],
                result["cells"][group][0], result["cells"][group][2],
            ])
    return pd.DataFrame(
        rows,
        columns=[
            "n_per_group", "group", "RR", "lo", "hi",
            "late_Q1", "late_Q5",
        ],
    )
