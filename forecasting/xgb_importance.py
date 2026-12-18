"""
Where do feature groups split in a saved XGB forecaster (--save-model)?
- groups follow prepare_xgb_data layout: [lag ch 0 | lag ch 1 | ...] x W, time feats, bus id
- per group: split count/share, total gain share, share of splits at depth <= --top-depth, root share
- top features by gain, named <group>[t-<lag>]

Usage: python forecasting/xgb_importance.py --model <stem>.xgb_model.ubj [--lag-names own_pd,total_pd] [--out-csv <p>]
"""

import argparse
import json

import numpy as np
import pandas as pd
import xgboost as xgb


def feature_names(n_feat, win, lag_names):
    names, groups = [], []
    for g in lag_names:
        names += [f"{g}[t-{win - j}]" for j in range(win)]
        groups += [g] * win
    n_time = n_feat - win * len(lag_names) - 1
    if n_time < 0:
        raise ValueError(f"{n_feat} features < {win} x {len(lag_names)} lag channels + bus id")
    names += [f"time[{i}]" for i in range(n_time)] + ["bus_id"]
    groups += ["time"] * n_time + ["bus_id"]
    return names, groups


def split_table(trees):
    """One row per split node: feature, depth, gain (NaN if the dump has no loss_changes)."""
    rows = []
    for tree in trees:
        left, right = tree["left_children"], tree["right_children"]
        gain = tree.get("loss_changes")
        depth = {0: 0}
        stack = [0]
        while stack:
            i = stack.pop()
            if left[i] == -1:
                continue
            rows.append((tree["split_indices"][i], depth[i], gain[i] if gain is not None else np.nan))
            for c in (left[i], right[i]):
                depth[c] = depth[i] + 1
                stack.append(c)
    return pd.DataFrame(rows, columns=["feature", "depth", "gain"])


def main():
    ap = argparse.ArgumentParser(description="Feature-group split/gain stats of a saved XGB forecaster.")
    ap.add_argument("--model", required=True, help="<stem>.xgb_model.ubj from run_benchmark_temporal --save-model")
    ap.add_argument("--input-window", type=int, default=336)
    ap.add_argument("--lag-names", default="own_pd,total_pd", help="lag channel names, in channel order")
    ap.add_argument("--top-depth", type=int, default=2)
    ap.add_argument("--out-csv", default=None, help="per-feature stats")
    a = ap.parse_args()

    booster = xgb.Booster()
    booster.load_model(a.model)
    model = json.loads(booster.save_raw(raw_format="json"))["learner"]
    n_feat = int(model["learner_model_param"]["num_feature"])
    names, groups = feature_names(n_feat, a.input_window, a.lag_names.split(","))

    trees = model["gradient_booster"]["model"]["trees"]
    s = split_table(trees)
    s["group"] = np.asarray(groups)[s["feature"]]
    top = s[s["depth"] <= a.top_depth]
    g = pd.DataFrame({
        "n_splits": s.groupby("group").size(),
        "split_share": s.groupby("group").size() / len(s),
        "gain_share": s.groupby("group")["gain"].sum() / s["gain"].sum(),
        f"depth<={a.top_depth}_share": top.groupby("group").size() / len(top),
        "root_share": s[s["depth"] == 0].groupby("group").size() / (s["depth"] == 0).sum(),
    }).fillna(0.0)
    print(f"{a.model}: {n_feat} features, {len(trees)} trees, {len(s)} splits")
    if s["gain"].isna().all():
        print("no loss_changes in the model dump: gain columns are empty")
    print(g.sort_values("gain_share", ascending=False).round(4).to_string())

    f = s.groupby("feature").agg(n_splits=("depth", "size"), gain=("gain", "sum"), mean_depth=("depth", "mean"))
    f.insert(0, "name", np.asarray(names)[f.index])
    print("\ntop 15 features by total gain:")
    print(f.sort_values("gain", ascending=False).head(15).round(3).to_string())
    if a.out_csv:
        f.to_csv(a.out_csv)


if __name__ == "__main__":
    main()
