"""Physics-loss ablation (E2E, case118, H=24, 3 seeds each) -> table rows, run from repo root.
  - in: results/_ablation_nophys/ ('_' -> not aggregated): metrics_<arm>_s<S>.csv (run metrics), corrected_gap.py
    on the Q-limit ex-post per seed: seeds/corrgap_qlim_s<S>.csv (base) and cg_ablation_s<S>.csv
  - table13_nophys_rows.tex: mean +/- std over seeds; violation "mean" = mean violation per violating element
"""
import pandas as pd

IN = "eval/results/_ablation_nophys"
OUT = "eval/results/combined/table13_nophys_rows.tex"
SEEDS = (0, 1, 2)
ARMS = {  # arm (= table column order) -> per-seed corrected_gap CSV
    "base": "eval/results/combined/seeds/corrgap_qlim_s{}.csv",
    "nophys": f"{IN}/cg_ablation_s{{}}.csv",
}
ROWS = [  # source, metric, row label, display scale, decimals
    ("run", "Generator Pg RMSE", "RMSE $P_g$ [MW]", 1, 2),
    ("run", "Vm RMSE", "RMSE $|V|$ [$10^{-3}$\\,p.u.]", 1e3, 2),
    ("run", "Va RMSE", "RMSE $\\theta$ [deg]", 1, 2),
    ("cg", "Rebalanced Gap", "Rebalanced gap [\\%]", 1, 2),
    ("cg", "Vm Violation (%)", "$|V|$ violation [\\% samples]", 1, 1),
    ("cg", "Vm Violation (% elements)", "$|V|$ violation [\\% elements]", 1, 3),
    ("cg", "Vm Violation Mean (p.u.)", "$|V|$ violation, mean [$10^{-3}$\\,p.u.]", 1e3, 2),
    ("cg", "Thermal Overload (%)", "Thermal overload [\\% samples]", 1, 1),
    ("cg", "Thermal Overload (% elements)", "Thermal overload [\\% elements]", 1, 2),
    ("cg", "Thermal Overload Mean (% of rating)", "Thermal overload, mean [\\% of rating]", 1, 2),
]


def select(path):
    """case118 H=24 E2E rows of a corrected_gap CSV"""
    d = pd.read_csv(path)
    return d[(d["case"] == "case118_ieee") & (d["horizon"] == 24) & (d["optimizer"] == "e2e")]


def per_seed(arm, source, metric):
    if source == "run":
        return pd.Series([pd.read_csv(f"{IN}/metrics_{arm}_s{s}.csv").set_index("Metric").loc[metric, "Value"]
                          for s in SEEDS], dtype=float)
    return pd.Series([select(ARMS[arm].format(s)).set_index("metric").loc[metric, "mean"] for s in SEEDS])


lines = []
for source, metric, label, scale, dec in ROWS:
    cells = []
    for arm in ARMS:
        v = per_seed(arm, source, metric) * scale
        cells.append(f"{v.mean():.{dec}f} $\\pm$ {v.std():.{dec}f}")
        print(f"{arm:7s} {metric}: " + ", ".join(f"{x:.4g}" for x in v))
    lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
with open(OUT, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"Wrote {OUT}")
