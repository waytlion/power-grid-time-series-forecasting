# Table 1: core metrics (opt gap, active/reactive res) across grid sizes at horizon = 6,
#          arms filtered to the best forecaster per optimizer (by opt gap)
# Table 2: full performance metrics (opt gap, MAE Pd/Pg/Vm/Va, active/reactive res),
#          case118 fixed, over all horizons, best forecaster per optimizer
# Table 3: case118, horizon = 24 fixed. inequality constraints, mean value only
# Table 4: horizon = 1 fixed, all cases, timing per pipeline step (inference per decision + training)
# Table 5 (appendix): full performance metrics across grid sizes over all horizons
# Table 6: core metrics (as Table 1), case118 fixed, over all horizons, best forecaster per optimizer
# Table 7: raw + rebalanced opt gap (ex-post AC-PF, distributed slack), case118, all horizons, best forecaster
# Table 8 (appendix, Q2): gap + summed Pg / allocation error, all grids and horizons
# Table 9 (Q3): rebalanced gap + limit violations after the ex-post AC-PF, all grids, horizon = 6 (frequency + magnitude)
# Table 10 / 11 (appendix, Q3): violation frequency / magnitude, all grids and horizons
# Table 12 (appendix, Q1): RMSE of the predicted state, all grids and horizons (forecaster rule of rmse_slide)

"""One-shot: combined CSV (+ corrected_gap CSV) -> 12 LaTeX tables (metrics as columns, models as rows). No config, just run it.
Ex-post variant (Q limits on / off) of tables 7-11: plot_rmse.VARIANT (env EXPOST_VARIANT)."""
import math

import pandas as pd

from colors import OPT_LABELS as ARM_LABELS
from plot_rmse import CORR_IN, QLIM, best_forecaster_pd, best_forecaster_per_metric, h_label, keep_forecasters

IN = "eval/results/combined/case118_combined.csv"
VOL_ALLOC_IN = "eval/results/combined/volume_alloc.csv"
OUT_DIR = "eval/results/combined"

CASE_LABELS = {"case14_ieee": "case14", "case118_ieee": "case118", "case500_goc": "case500"}
CASE_ORDER = {"case14": 0, "case118": 1, "case500": 2}  # by grid size, not lexical
FC_LABELS = {"snaive": "SNaive", "xgb_tot": "XGB", "true": "True", "none": "None", "sarima": "SARIMA"}
OPT_ORDER = {"ac": 0, "dc": 1, "surrogate": 2, "e2e": 3}
FC_ORDER = {"snaive": 0, "sarima": 1, "xgb_tot": 3, "true": 4, "none": 5}

PERF_METRICS = {
    "Mean Optimality Gap": "Opt. Gap \\% (mean)",
    "Residual P (MAE)": "Res. P (MAE)",
    "Residual Q (MAE)": "Res. Q (MAE)",
    "MAE Pd": "MAE $P_d$",
    "Generator Pg MAE": "MAE $P_g$",
    "Vm MAE": "MAE $V_m$",
    "Va MAE": "MAE $V_a$",
}
# Core comparison metrics: optimality gap + power-balance residuals (realized loads)
CORE_METRICS = {
    "Mean Optimality Gap": "Opt. Gap \\% (mean)",
    "Residual P (MAE)": "Res. P (MAE)",
    "Residual Q (MAE)": "Res. Q (MAE)",
}
# rebalanced opt gap (per scenario): PF-solved dispatch of the ex-post AC-PF (distributed slack), re-costed.
# ML arms: mean over seeds (corrected_gap.py aggregates the per-seed ex-post PF runs)
CORR_GAP_METRICS = {
    "Optimality Gap (recomputed)": "Opt. Gap \\%",
    "Signed Optimality Gap": "Signed Opt. Gap \\%",
    "Mean dPg (MW)": "$\\Delta P$ (MW)",
    "Mean |dPg| (%)": "$|\\Delta P|$ \\%",
    "Rebalancing Cost (under-supply)": "$R^{+}$ \\%",
    "Rebalancing Cost (over-supply)": "$R^{-}$ \\%",
    "Rebalanced Gap": "Rebal. Gap \\%",
    "Signed Rebalanced Gap": "Signed Rebal. Gap \\%",
    "Thermal Overload (%)": "Thermal \\%",
}
INEQ_METRICS = {
    "pg viol. mean": "$P_g$ viol.",
    "qg viol. mean": "$Q_g$ viol.",
    "vm viol. mean": "$V_m$ viol.",
    "angle viol. mean": "Angle viol.",
    "thermal viol. mean": "Thermal viol.",
}

# allocation error per arm (eval/generate_metrics/volume_alloc.py, per seed) -> tidy rows, mean / std over seeds
alloc = pd.read_csv(VOL_ALLOC_IN).groupby(["case", "horizon", "optimizer", "forecaster"])["alloc_mw"]
alloc = alloc.agg(["mean", "std", "count"]).reset_index().assign(metric="Mean Allocation (MW)")
# seed std of the Q2 / Q3 means: per-seed corrected_gap runs (barnard 41954220, --seeds <s>); quantiles / max are over
# pooled seeds -> no std; std only for arms with > 1 seed (2-step AC / DC deterministic)
SEEDS_IN = "eval/results/combined/seeds/corrgap_qlim_s{}.csv"
KEY = ["case", "horizon", "optimizer", "forecaster", "metric"]
corr = pd.read_csv(CORR_IN)
if QLIM:
    per_seed = pd.concat([pd.read_csv(SEEDS_IN.format(s)) for s in range(3)])
    per_seed = per_seed[~per_seed["metric"].str.contains(r" (?:Median|P99|Max) \(")]
    corr = corr.merge(per_seed.groupby(KEY)["mean"].std().rename("std").reset_index(), on=KEY, how="left")
    corr.loc[corr["count"] <= 1, "std"] = float("nan")
df = pd.concat([pd.read_csv(IN), corr, alloc], ignore_index=True)
df = keep_forecasters(df)
vm = df[df["metric"].str.match(r"Vm Violation (Mean|Median|P99) \(p\.u\.\)")]
df = pd.concat([df, vm.assign(metric=vm["metric"].str.replace("(p.u.)", "(1e-3 p.u.)", regex=False),
                              mean=vm["mean"] * 1e3, std=vm["std"] * 1e3)], ignore_index=True)  # 3-decimal tables flatten p.u. values
# Q3 mean per violating element: same rule as the quantiles (>= corrected_gap.MIN_EL elements, seeds pooled; P99 NaN below)
p99 = df[df["metric"].str.contains(" P99 (", regex=False)].dropna(subset=["mean"])
enough = set(zip(p99["case"], p99["horizon"], p99["optimizer"], p99["forecaster"],
                 p99["metric"].str.replace(" P99 (", " Mean (", regex=False)))
key = zip(df["case"], df["horizon"], df["optimizer"], df["forecaster"], df["metric"])
df = df[~df["metric"].str.match(r"(Thermal Overload|Vm Violation|Qg Violation) Mean \(")
        | pd.Series([k in enough for k in key], index=df.index)]
df["model"] = df["optimizer"].map(ARM_LABELS) + " (" + df["forecaster"].map(FC_LABELS) + ")"  # text's arm names
df.loc[df["optimizer"] == "e2e", "model"] = "E2E"
df["case_label"] = df["case"].map(CASE_LABELS)
df["model_order"] = df["optimizer"].map(OPT_ORDER) * 10 + df["forecaster"].map(FC_ORDER)


def filter_best_forecaster(d, metric="Mean Optimality Gap"):
    """Keep the best forecaster per (case, horizon, optimizer), chosen by lowest `metric` (default: mean optimality
    gap) -- one row per arm (AC / DC / Surrogate / E2E). Best is picked per horizon so a forecaster
    missing a hard horizon can't win on a partial-coverage average. E2E has a single forecaster
    (none) so it passes through unchanged."""
    gap = d[d["metric"] == metric]
    best = gap.loc[gap.groupby(["case", "horizon", "optimizer"])["mean"].idxmin()]
    keep = set(zip(best["case"], best["horizon"], best["optimizer"], best["forecaster"]))
    key = zip(d["case"], d["horizon"], d["optimizer"], d["forecaster"])
    return d[pd.Series([k in keep for k in key], index=d.index)]


def write_table(sub, metrics, out_path, caption, label, group_col=None, group_labels=None,
                sub_group_col=None, sub_group_labels=None, longtable=False, fmt=None, header_groups=None,
                with_std=False, bold_best=False):
    """group_col: optional column ('case_label' or 'horizon') whose distinct values get their
    own \\multicolumn section header, so it's clear where each case/horizon's rows start.
    sub_group_col: optional second-level column, emitted as an indented sub-header within
    each group_col section (e.g. case as major section, horizon as minor).
    longtable=True emits a longtable that breaks across pages and repeats the header, instead
    of a resizebox'd float (which can't page-break and so gets cut off when too tall).
    Longtable in \\footnotesize with narrow column padding (no resizebox possible).
    Requires \\usepackage{longtable} (+ booktabs) in the preamble.
    fmt: value -> str (default: rounded to 3 decimals).
    header_groups: [(title, n_columns), ...] over the metric columns -> extra header row with \\cmidrule
    with_std: append ' +/- std' where a std over seeds exists (> 1 seed); needs fmt
    bold_best: lowest value per row block + column in bold (ties at the printed precision all bold; skipped when
      all rows print the same)
    also writes <out>_rows.tex: data rows only, \\input by the hand-edited MA-tex wrapper (caption, label, header)"""
    sub = sub[sub["metric"].isin(metrics)].dropna(subset=["mean"]).copy()  # undefined (e.g. no violation) -> "--"
    sub["val"] = sub["mean"].map(fmt) if fmt else sub["mean"].round(3).astype(str)
    sub["mval"] = sub["val"]  # printed mean: bold ties are decided on it, not on the +/- part
    if with_std:
        has = sub["std"].notna() & (sub["std"] > 0)  # no '+/- 0' (e.g. no violation in any seed)
        sub.loc[has, "val"] += " $\\pm$ " + sub.loc[has, "std"].map(fmt)

    cols = list(metrics)
    n_cols = 1 + len(cols)
    col_fmt = "l" + "r" * len(cols)
    header = "Arm & " + " & ".join(metrics.values()) + " \\\\"
    if header_groups:
        starts = [2 + sum(n for _, n in header_groups[:i]) for i in range(len(header_groups))]
        header = (" & " + " & ".join(f"\\multicolumn{{{n}}}{{c}}{{{t}}}" for t, n in header_groups) + " \\\\\n"
                  + " ".join(f"\\cmidrule(lr){{{s}-{s + n - 1}}}" for s, (_, n) in zip(starts, header_groups))
                  + "\n" + header)

    if longtable:
        lines = [
            "\\begingroup\\footnotesize\\setlength{\\tabcolsep}{3pt}",  # no resizebox in a longtable -> shrink to fit
            f"\\begin{{longtable}}{{{col_fmt}}}",
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
            "\\toprule", header, "\\midrule", "\\endfirsthead",
            f"\\multicolumn{{{n_cols}}}{{c}}{{\\tablename\\ \\thetable{{}} -- continued}} \\\\",
            "\\toprule", header, "\\midrule", "\\endhead",
            "\\midrule",
            f"\\multicolumn{{{n_cols}}}{{r}}{{\\textit{{continued on next page}}}} \\\\",
            "\\endfoot",
            "\\bottomrule", "\\endlastfoot",
        ]
    else:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            # shrink only when wider than the text block; never upscale a narrow table
            # (upscaling blows the font up and the table spills the page height)
            "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
            f"\\begin{{tabular}}{{{col_fmt}}}",
            "\\toprule", header, "\\midrule",
        ]
    body_start = len(lines)

    def _sorted_groups(block, col):
        # explicit case order (by grid size); else numeric-aware so horizons read 1, 6, 24
        vals = list(block[col].dropna().unique())
        if all(v in CASE_ORDER for v in vals):
            return sorted(vals, key=CASE_ORDER.get)
        try:
            return sorted(vals, key=lambda v: float(v))
        except (TypeError, ValueError):
            return sorted(vals)

    def emit_rows(block):
        if bold_best:
            block = block.copy()
            for _, g in block.groupby("metric"):
                if g["mval"].nunique() > 1:
                    best = g.loc[g["mean"].idxmin(), "mval"]
                    tie = g.index[g["mval"] == best]
                    block.loc[tie, "val"] = [f"\\textbf{{{best}}}{v[len(best):]}" for v in block.loc[tie, "val"]]
        piv = block.pivot_table(index=["model", "model_order"], columns="metric",
                                 values="val", aggfunc="first")
        piv = piv.reindex(columns=cols).fillna("--")
        piv = piv.reset_index().sort_values("model_order")
        for _, r in piv.iterrows():
            lines.append(r["model"] + " & " + " & ".join(r[c] for c in cols) + " \\\\")

    def emit_section(block):
        if sub_group_col is None:
            emit_rows(block)
            return
        for j, sg in enumerate(_sorted_groups(block, sub_group_col)):
            if j > 0:
                lines.append("\\addlinespace[2pt]")
            sgl = sub_group_labels(sg) if sub_group_labels else str(sg)
            lines.append(f"\\multicolumn{{{n_cols}}}{{@{{}}l}}{{\\quad {sgl}}} \\\\[2pt]")
            emit_rows(block[block[sub_group_col] == sg])

    if group_col is None:
        emit_section(sub)
    else:
        groups = _sorted_groups(sub, group_col)
        for i, g in enumerate(groups):
            if i > 0:
                lines.append("\\midrule")
            gl = group_labels(g) if group_labels else str(g)
            lines.append(f"\\multicolumn{{{n_cols}}}{{@{{}}l}}{{\\textit{{{gl}}}}} \\\\[2pt]")
            emit_section(sub[sub[group_col] == g])

    rows_path = out_path.removesuffix(".tex") + "_rows.tex"
    with open(rows_path, "w") as f:
        f.write("\n".join(lines[body_start:] + [""]))
    if longtable:
        lines += ["\\end{longtable}", "\\endgroup", ""]
    else:
        lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path} (+ {rows_path})")


# Table 1: core metrics across grid sizes at horizon = 6, best 2-step forecaster per optimizer
write_table(
    filter_best_forecaster(df[df["horizon"] == 6]),
    CORE_METRICS,
    f"{OUT_DIR}/table1_core_grid_h6.tex",
    "Optimality gap and power-balance residuals across grid sizes "
    "(horizon $H=6$; best 2-step forecaster per optimizer).",
    "tab:core_grid_h6",
    group_col="case_label",
    group_labels=lambda g: g,
)

# Table 2: full performance metrics across horizons, case118 fixed, best forecaster per optimizer
write_table(
    filter_best_forecaster(df[df["case"] == "case118_ieee"]),
    PERF_METRICS,
    f"{OUT_DIR}/table2_perf_case118_horizons.tex",
    "Performance metrics across forecast horizons (case118; best forecaster per optimizer).",
    "tab:perf_case118_horizons",
    group_col="horizon",
    group_labels=lambda h: f"Horizon {h_label(int(h))}",
)

# Table 3: mean inequality constraint violations, case118 & horizon=24 fixed (DC excluded --
# DC has no inequality constraints in its formulation, so its rows are meaningless here)
write_table(
    df[(df["case"] == "case118_ieee") & (df["horizon"] == 24) & (df["optimizer"] != "dc")],
    INEQ_METRICS,
    f"{OUT_DIR}/table3_ineq_case118_h24.tex",
    "Mean inequality constraint violations (case118, horizon = 24).",
    "tab:ineq_case118_h24",
)

# Table 4 (computational cost, H = 1): inference per decision (ms) + training (min) per pipeline step and grid
# - load forecast = full pipeline - OPF step (2-step AC rows; the same for every optimiser)
# - OPF step: range over the load forecasts fed to the solver (keep_forecasters set)
def timing_table(d, name, caption, label):
    t = d[d["horizon"] == 1].set_index(["case", "optimizer", "forecaster", "metric"])["mean"]
    num = lambda v: f"{v:#.2g}" if v < 10 else f"{v:.0f}"
    span = lambda v: num(v.min()) if num(v.min()) == num(v.max()) else f"{num(v.min())}--{num(v.max())}"
    fc = lambda f: lambda c: num((t[c, "ac", f, "full_pipeline_infer_s"] - t[c, "ac", f, "opf_step_infer_s"]) * 1e3)
    opf = lambda o: lambda c: span(t.xs((c, o, "opf_step_infer_s"), level=["case", "optimizer", "metric"]) * 1e3)
    train = lambda o, f: lambda c: num(t[c, o, f, "train_time_min"])
    none = lambda c: "--"
    groups = [("Load forecast", [("SARIMA", fc("sarima"), train("ac", "sarima")),
                                 ("XGB", fc("xgb_tot"), train("ac", "xgb_tot"))]),
              ("OPF step", [("AC-OPF", opf("ac"), none), ("DC-OPF", opf("dc"), none),
                            ("ML surrogate", opf("surrogate"), none)]),
              ("Load forecast and dispatch", [("E2E", lambda c: num(t[c, "e2e", "none", "full_pipeline_infer_s"] * 1e3),
                                               train("e2e", "none"))])]
    rows = []
    for i, (title, steps) in enumerate(groups):
        rows += ["\\addlinespace[2pt]"] * (i > 0) + [f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\[2pt]"]
        rows += [" & ".join([s] + [inf(c) for c in CASE_LABELS] + [tr(c) for c in CASE_LABELS]) + " \\\\"
                 for s, inf, tr in steps]
    head = ["\\begin{table}[t]", "\\centering\\footnotesize", f"\\caption{{{caption}}}\\label{{{label}}}",
            "\\begin{tabular}{lrrrrrr}", "\\toprule",
            " & \\multicolumn{3}{c}{Inference per decision (ms)} & \\multicolumn{3}{c}{Training (min)} \\\\",
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
            "Step & " + " & ".join(list(CASE_LABELS.values()) * 2) + " \\\\", "\\midrule"]
    with open(f"{OUT_DIR}/{name}_rows.tex", "w") as f:
        f.write("\n".join(rows) + "\n")
    with open(f"{OUT_DIR}/{name}.tex", "w") as f:
        f.write("\n".join(head + rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n")
    print(f"Wrote {OUT_DIR}/{name}.tex (+ {OUT_DIR}/{name}_rows.tex)")


timing_table(df, "table4_timing_h1",
             "Inference time per dispatch decision and training time per pipeline step ($H=1$). Load forecast: full "
             "2-step pipeline minus its OPF step. OPF step: range over the load forecasts fed to the solver. "
             "--: no training (AC-/DC-OPF) or not logged (ML surrogate).", "tab:timing_h1")

# Table 5 (appendix): full performance metrics across grid sizes, all forecast horizons
# (case = major section, horizon = minor sub-header within each case)
write_table(
    df,
    PERF_METRICS,
    f"{OUT_DIR}/table5_perf_grid_all_horizons.tex",
    "Performance metrics across grid sizes and forecast horizons.",
    "tab:perf_grid_all_horizons",
    group_col="case_label",
    group_labels=lambda g: g,
    sub_group_col="horizon",
    sub_group_labels=lambda h: f"Horizon {h_label(int(h))}",
    longtable=True,  # spans grid x all horizons -> too tall for one page; paginate
)

# Table 6: core metrics (as Table 1) across horizons, case118 fixed, best forecaster per optimizer
write_table(
    filter_best_forecaster(df[df["case"] == "case118_ieee"]),
    CORE_METRICS,
    f"{OUT_DIR}/table6_core_case118_horizons.tex",
    "Optimality gap and power-balance residuals across forecast horizons "
    "(case118; best 2-step forecaster per optimizer).",
    "tab:core_case118_horizons",
    group_col="horizon",
    group_labels=lambda h: f"Horizon {h_label(int(h))}",
)

# Table 7: raw + rebalanced opt gap (ex-post AC-PF, distributed slack), case118, all horizons
write_table(
    filter_best_forecaster(df[df["case"] == "case118_ieee"]),
    CORR_GAP_METRICS,
    f"{OUT_DIR}/table7_corr_gap_case118_horizons.tex",
    "Raw and rebalanced optimality gap across forecast horizons (case118; best 2-step forecaster "
    "per optimizer; E2E and 2-step surrogate: mean over three seeds). Rebal.: AC power flow on the realised load with the predicted "
    "dispatch as setpoints; the mismatch (forecast error and losses) is distributed over all in-service "
    "units in proportion to $P_{\\max}$ within their limits (distributed slack), and the PF-solved dispatch "
    "is re-costed. " + ("Generator reactive limits are enforced. " if QLIM else "") + "DC-OPF has no voltages: its dispatch runs with the case-file generator voltage setpoints. "
    "$R^{+}$/$R^{-}$: under-/over-supply contributions to the mean rebalancing cost (sum = mean). "
    "Thermal: share of samples with a line overload.",
    "tab:corr_gap_case118_horizons",
    group_col="horizon",
    group_labels=lambda h: f"Horizon {h_label(int(h))}",
)

# Table 8 (appendix, Q2): gaps (incl. no-refund robustness check) + summed Pg / allocation error across grids and
# horizons; forecaster per arm = lowest rebalanced gap (same operating state as gap_slide)
write_table(
    filter_best_forecaster(df, "Rebalanced Gap"),
    {"Optimality Gap (recomputed)": "raw", "Rebalanced Gap": "rebal.", "No-refund Gap": "no-ref.",
     "Mean dPg (MW)": "$\\Delta P$", "Mean |dPg| (MW)": "$|\\Delta P|$", "Mean Allocation (MW)": "alloc."},
    f"{OUT_DIR}/table8_gap_supply_grid_all_horizons.tex",
    "Raw, rebalanced and no-refund optimality gap (over-supply pays the cost of the forecast setpoints), "
    "the summed $P_g$ error "
    "$\\Delta P = \\sum_g \\hat P_g - \\sum_g P^{*}_g$ (signed and absolute mean) and the allocation error "
    "$\\sum_g |\\hat P_g - P^{*}_g| - |\\Delta P|$ (mean) per forecast timestep, before rebalancing, across grids and "
    "horizons. 2-step: forecaster with the lowest rebalanced gap per optimizer; E2E and 2-step surrogate: mean $\\pm$ std over "
    "seeds.",
    "tab:gap_supply_grid_all_horizons",
    group_col="case_label",
    group_labels=lambda g: g,
    sub_group_col="horizon",
    sub_group_labels=lambda h: f"Horizon {h_label(int(h))}",
    longtable=True,
    header_groups=[("Optimality gap (\\%)", 3), ("Summed $P_g$ error (MW)", 2), ("Alloc. (MW)", 1)],
    fmt=lambda v: str(round(v, 3)),  # = the default format, needed for with_std
    with_std=QLIM,
)


# Q3: limit violations after the ex-post AC-PF; forecaster per arm = lowest rebalanced gap (same operating state as Q2)
Q3_GROUPS = {  # constraint group -> (header, magnitude unit; None = frequency only)
    "Thermal Overload": ("Thermal (lines)", "% of rating"),
    # Q limits on: Qg violation 0 by construction -> the shortfall shows in |V| or a diverged PF
    **({"Vm Violation": ("$|V|$ (buses)", "1e-3 p.u.")} if QLIM else
       {"Vm Violation": ("$|V|$ (PQ buses)", "1e-3 p.u."),
        "Qg Violation": ("$Q_{\\mathrm{g}}$ (generator buses)", "MVAr")}),
}
EL_SETS = ("lines, all buses" if QLIM else
           "lines, PQ buses, generator buses without the reference bus")
NONCONV = "Non-conv.: share of forecast timesteps whose power flow does not converge. "
# PV->PQ switching (diagnostic, not a constraint group): generator buses whose |V| leaves the setpoint because a unit
# hits its reactive limit (corrected_gap "Lost Voltage Control"; buses with a reactive range >= 1 MVAr)
PVPQ = {"Lost Voltage Control": ("PV$\\to$PQ (gen.\\ buses)", None)}
PVPQ_NOTE = ("PV$\\to$PQ: generator buses (reactive range at least 1\\,MVAr) that lose their voltage setpoint "
             "because a unit reaches its reactive limit (\\% $s$: at least one such bus). ")
Q3_COLS = {  # column kind -> (metric template (group, unit), label, caption term)
    "smp": ("{} (%)", "\\% $s$", "share of forecast timesteps $s$ with at least one violation (\\% $s$)"),
    "el": ("{} (% elements)", "\\% el.", f"share of elements violated per forecast timestep (\\% el.; {EL_SETS})"),
    "mean": ("{} Mean ({})", "mean", "mean"),
    "median": ("{} Median ({})", "median", "median"),
    "p99": ("{} P99 ({})", "P99", "99th percentile (P99)"),
}
SEVERITY = ("mean", "median", "p99")  # statistics of the violation over the violating elements
GAP_REB = "$\\gamma^{\\mathrm{reb}}$"  # = MA-tex \gapreb (tables_to_svg has no notation.tex)


def q3_fmt(v):
    """exact 0 -> '0'; < 0.1: 2 significant digits (tiny shares stay visible); else 2 decimals"""
    if v == 0:
        return "0"
    return f"{v:.{1 - math.floor(math.log10(abs(v)))}f}" if abs(v) < 0.1 else f"{v:.2f}"


def q3_table(d, kinds, name, title, label, gap=False, pvpq=False, **kw):
    """one Q3 table: per constraint group the columns `kinds` (keys of Q3_COLS); gap: rebalanced gap first;
    pvpq: + PV->PQ switching share; Q limits on: + diverged share in frequency tables"""
    groups = Q3_GROUPS | (PVPQ if pvpq else {})
    cols = {g: [k for k in kinds if unit or k not in SEVERITY]  # PV->PQ: frequency only (unit None)
            for g, (_, unit) in groups.items()}
    div = QLIM and "smp" in kinds
    metrics = {"Rebalanced Gap": "\\%"} if gap else {}
    metrics |= {Q3_COLS[k][0].format(g, groups[g][1]): Q3_COLS[k][1] for g, ks in cols.items() for k in ks}
    metrics |= {"Diverged (%)": "\\% $s$"} if div else {}
    terms = [Q3_COLS[k][2] for k in kinds if k not in SEVERITY]
    if sev := [Q3_COLS[k][2] for k in kinds if k in SEVERITY]:
        terms.append(", ".join(sev) + " of the violation over all violating elements (thermal in \\% of the rating "
                     "above 100\\,\\%, $|V|$ in $10^{-3}$\\,p.u." + ("" if QLIM else ", $Q_{\\mathrm{g}}$ in MVAr") + ")")
    quant = [Q3_COLS[k][1] for k in kinds if k in SEVERITY and k != "mean"]  # quantiles: seeds pooled, no std
    seeds = (" $\\pm$ std" if kw.get("with_std") else "") + " over three seeds" \
        + (f", {' and '.join(quant)} over the pooled seeds" if quant else "")
    caption = ((f"Rebalanced optimality gap ({GAP_REB}) and constraint" if gap else "Constraint")
               + f" violations after the ex-post AC power flow{title}. Lower is better for every metric. "
               + "Per constraint group: " + "; ".join(terms) + ". " + (PVPQ_NOTE if pvpq else "")
               + (NONCONV if div else "") + "0 = no violation"
               + ("; -- = fewer than 100 violating elements" if sev else "")
               + ". 2-step: forecaster with the lowest rebalanced gap per optimiser; E2E and 2-step surrogate: mean" + seeds
               + ". DC: generator voltage setpoints from the case file (1.0\\,p.u.), since DC-OPF has no voltages.")
    write_table(filter_best_forecaster(d, "Rebalanced Gap"), metrics, f"{OUT_DIR}/{name}.tex", caption, label,
                group_col="case_label", group_labels=lambda g: g, fmt=q3_fmt, bold_best=True,
                header_groups=[(GAP_REB, 1)] * gap + [(groups[g][0], len(ks)) for g, ks in cols.items() if ks]
                + [("Non-conv.", 1)] * div, **kw)


ALL_H = dict(sub_group_col="horizon", sub_group_labels=lambda h: f"Horizon {h_label(int(h))}", longtable=True)
# Table 9 (main text, Q3): H = 6, rebalanced gap + frequency + severity
q3_table(df[df["horizon"] == 6], ("smp", "el", "mean", "p99"), "table9_violations_h6", f" ({h_label(6)})",
         "tab:violations_h6", gap=True)
# Tables 10 + 11 (appendix, Q3): all horizons, frequency / severity (one table would be too wide)
q3_table(df, ("smp", "el"), "table10_violations_share_all_horizons", ": frequency",
         "tab:violations_share_all_horizons", with_std=QLIM, pvpq=QLIM, **ALL_H)
q3_table(df, ("mean", "median", "p99"), "table11_violations_magnitude_all_horizons", ": magnitude",
         "tab:violations_magnitude_all_horizons", with_std=QLIM, **ALL_H)

# Table 12 (appendix, Q1): RMSE per arm, all grids and horizons; 2-step forecaster per variable as in rmse_slide
# - Pd: the shared 2-step forecast (best forecaster, same for all 2-step arms) repeated per 2-step row
# - reference row: 2-step AC with the SNaive load forecast (load-driven error of a naive forecast, Q1 voltages)
Q1_RMSE = {"RMSE Pd": "$P_d$ [MW]", "Generator Pg RMSE": "$P_g$ [MW]", "Vm RMSE": "$|V|$ [$10^{-3}$\\,p.u.]",
           "Va RMSE": "$\\theta$ [deg]"}
fc = best_forecaster_pd(df)
pd_e2e = best_forecaster_per_metric(df, "RMSE Pd").query("optimizer == 'e2e'")  # keeps its seed std
q1 = pd.concat([fc[fc["series"] != "E2E"].assign(optimizer=o, metric="RMSE Pd") for o in ("ac", "dc", "surrogate")]
               + [pd_e2e] + [best_forecaster_per_metric(df, m) for m in list(Q1_RMSE)[1:]], ignore_index=True)
q1 = q1.assign(model=q1["optimizer"].map(ARM_LABELS), model_order=q1["optimizer"].map(OPT_ORDER))
sn = df[(df["optimizer"] == "ac") & (df["forecaster"] == "snaive") & df["metric"].isin(Q1_RMSE)]
q1 = pd.concat([q1, sn.assign(model="2-step AC (SNaive)", model_order=OPT_ORDER["ac"] + 0.5)], ignore_index=True)
q1.loc[q1["metric"] == "Vm RMSE", ["mean", "std"]] *= 1e3
q1["case_label"] = q1["case"].map(CASE_LABELS)
write_table(q1, Q1_RMSE, f"{OUT_DIR}/table12_rmse_all_horizons.tex",
            "RMSE of the predicted operating state per arm across grids and horizons. 2-step: best forecaster per "
            "variable; $P_d$ is the forecast shared by all 2-step arms. 2-step AC (SNaive): 2-step AC with the "
            "seasonal naive load forecast, as a reference. E2E and 2-step surrogate: mean $\\pm$ std over three seeds (E2E "
            "on case500: two seeds at $H=1$, one seed at $H=6$ and $H=24$, no std). -- = not predicted (DC-OPF has no "
            "voltage magnitudes).",
            "tab:rmse_all_horizons", group_col="case_label", group_labels=lambda g: g, fmt=lambda v: f"{v:.2f}",
            with_std=True, **ALL_H)
