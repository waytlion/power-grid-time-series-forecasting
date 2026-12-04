"""Pg volume / allocation split (MW) + loss shift for all arms -> tidy CSV (table 8 allocation column).
- per forecast timestep, e = P_hat - P* per generator: volume |sume|, allocation sum|e| - |sume| (split of Q1 step 5, before
  rebalancing)
- after rebalancing (converged): same split on e = P_tilde - P*, P_tilde per unit rebuilt analytically from the stored sumP_tilde
  (rebalance()); volume = |loss shift|, allocation = own allocation + network-blind rebalancing shift
  (alloc_post_mw; alloc_conv_mw = pre-rebalancing allocation on the same converged samples)
- loss shift = sumP_tilde - sumP* (ex-post PF, converged) = actual - optimal losses (same load)
- inputs via expost_pf loaders (same alignment); gate: mean volume == ex-post mean |sumP_hat - sumP*|
Usage (from Thesis_Repo root, inside a barnard job, ~40 min on 4 CPUs):
    python eval/generate_metrics/volume_alloc.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from expost_pf import PHASE1C, TOL_P, load_exact, load_ml, load_truth, resolve_run
from gridfm_datakit.network import load_net_from_pglib
from gridfm_datakit.utils.idx_gen import PMIN, PMAX

EXPOST = PHASE1C / "expost_pf_v4_qlim"
CASES = ["case14_ieee", "case118_ieee", "case500_goc"]
FCS = ["xgb", "xgb_tot", "sarima", "snaive"]
OPT = {"exact": "ac", "dc": "dc", "surrogate": "surrogate", "e2e": "e2e"}


def configs(seeds):
    """(arm, forecaster, seed, expost_pf tag)"""
    for arm in ("exact", "dc"):
        for fc in FCS:
            yield arm, fc, None, f"{arm}_{fc}"
    for fc in FCS:
        for s in seeds:
            yield "surrogate", fc, s, f"surrogate_{fc}_s{s}"
    for s in seeds:
        yield "e2e", None, s, f"e2e_s{s}"


def predict(arm, case, H, fc, seed):
    if arm in ("exact", "dc"):
        return load_exact(case, H, fc, dc=arm == "dc")
    names = ([f"surrogate_{case}_{fc}_h{H}_s{seed}"] if arm == "surrogate" else
             [f"base_e2e_{n}_h{H}_s{seed}" for n in (case, case.split("_")[0])])
    run = resolve_run(names, case)
    if run is None:
        raise FileNotFoundError(names)
    return load_ml(arm, case, H, run)


def rebalance(pg, total, pmin, pmax):
    """analytic P_tilde of the ex-post PF: sumP_tilde - sumP_hat spread prop. to Pmax (OLF distributed slack, useActiveLimits)
    - units clamped at Pmin / Pmax drop out, the remainder is re-spread over the rest
    - units with P_hat outside their limits keep P_hat (same noise clip as expost_pf._solve)
    - pg [n, gen], total = sumP_tilde [n]"""
    lim = np.clip(pg, pmin, pmax)
    out = np.abs(pg - lim) > TOL_P
    p = np.where(out, pg, lim)
    free = ~out & (pmax > 0)
    rem = total - p.sum(1)
    for _ in range(pg.shape[1]):
        w = np.where(free, pmax, 0.0)
        s = w.sum(1, keepdims=True)
        want = p + rem[:, None] * w / np.where(s > 0, s, 1)
        new = np.where(free, np.clip(want, pmin, pmax), p)
        free &= new == want
        rem -= (new - p).sum(1)
        p = new
        if np.abs(rem).max() < 1e-6:
            break
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("eval/results/combined/volume_alloc.csv"))
    ap.add_argument("--cases", nargs="+", default=CASES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    rows = []
    for case in a.cases:
        net = load_net_from_pglib(case)
        pmin, pmax = (net.gens[net.idx_gens_in_service, c] for c in (PMIN, PMAX))
        for H in (1, 6, 24):
            for arm, fc, seed, tag in configs(a.seeds):
                xp = EXPOST / case / f"h{H}" / f"{tag}.parquet"
                if not xp.exists():
                    continue
                try:
                    pred = predict(arm, case, H, fc, seed)
                except FileNotFoundError as e:
                    print(f"SKIP {case} h{H} {tag}: {e!r}", flush=True)
                    continue
                hours, gt = load_truth(case, pred["target"])
                i = np.searchsorted(hours, pred["target"])
                assert np.array_equal(hours[i], pred["target"]), f"{tag}: target hours missing"
                e = pred["pg"] - gt["pg"][i]
                vol = np.abs(e.sum(1))
                alloc = np.abs(e).sum(1) - vol
                x = pd.read_parquet(xp, columns=["target", "k", "status", "pg_pred_mw", "pg_pf_mw", "pg_true_mw"])
                gate = (x.pg_pred_mw - x.pg_true_mw).dropna().abs().mean()
                assert abs(vol.mean() - gate) < 1e-3, f"{tag}: volume {vol.mean():.4f} != ex-post {gate:.4f}"
                c = x[x.status == "converged"]
                loss = c.pg_pf_mw - c.pg_true_mw
                key = pd.DataFrame(dict(target=pred["target"], k=pred["k"], row=np.arange(len(e))))
                j = c[["target", "k"]].merge(key, how="left", validate="one_to_one")["row"].to_numpy()
                e_post = rebalance(pred["pg"][j], c.pg_pf_mw.to_numpy(), pmin, pmax) - gt["pg"][i[j]]
                alloc_post = np.abs(e_post).sum(1) - np.abs(e_post.sum(1))
                rows.append(dict(case=case, horizon=H, optimizer=OPT[arm], forecaster=fc or "none", seed=seed,
                                 n=len(e), volume_mw=vol.mean(), alloc_mw=alloc.mean(), signed_mw=e.sum(1).mean(),
                                 abs_sum_mw=np.abs(e).sum(1).mean(), loss_shift_mw=loss.mean(),
                                 loss_shift_abs_mw=loss.abs().mean(), n_converged=len(c),
                                 alloc_conv_mw=alloc[j].mean(), alloc_post_mw=alloc_post.mean()))
                print(f"{case} h{H} {tag}: n={len(e)} vol={vol.mean():.2f} alloc={alloc.mean():.2f} "
                      f"alloc_post={alloc_post.mean():.2f} loss={loss.mean():+.2f} MW", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)  # partial results survive a crash
    print(f"Wrote {a.out} ({len(rows)} configs)")


if __name__ == "__main__":
    main()
