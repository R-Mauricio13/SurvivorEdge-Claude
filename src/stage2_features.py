"""Stage 2b: measure transformations (T1-T3) and derived features (F1-F4) with the linear baseline.

Part 1: each candidate alone against the reference baseline (share ~ win_prob).
Part 2: forward selection. Each round tries every remaining candidate on top of the current set and keeps
the best one only if it lowers 2023 RMSE and its week-bootstrap 95% interval lies entirely below 0.
All choices use the 2023 tuning rows only.

Usage (from the repo root):
    python -m src.stage2_features
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .build_dataset import load_raw
from .evaluate import rmse_diff_ci, score
from .features import GROUPS, add_features
from .models import LinearShareModel
from .stage2_cleaning import load_fixed

OUT_DIR = config.RESULTS_DIR / "stage2"
LOG_C_GRID = [0.05, 0.1, 0.5]
HISTORY_FEATURES = ["prior_usage", "win_pct_prior"]


@dataclass(frozen=True)
class Spec:
    features: tuple[str, ...] = ("win_prob",)
    log_c: float | None = None
    applied: tuple[str, ...] = field(default=())

    def label(self) -> str:
        t = f"log(share+{self.log_c})" if self.log_c is not None else "share"
        return f"{t} ~ " + " + ".join(self.features)


def apply(spec: Spec, cand: str, best_c: float) -> Spec:
    feats = list(spec.features)
    log_c = spec.log_c
    if cand == "T1_log_target":
        log_c = best_c
    elif cand == "T2_logit_win_prob":
        feats = ["logit_win_prob" if f == "win_prob" else f for f in feats]
    else:
        feats += GROUPS[cand]
    return Spec(tuple(feats), log_c, spec.applied + (cand,))


def evaluate(spec: Spec, train, tune, ref_pred=None) -> dict:
    model = LinearShareModel(list(spec.features), spec.log_c).fit(train)
    pred = model.predict(tune)
    res = score(tune, pred)
    res.update({"spec": spec.label(), "params": model.params(), "_pred": pred})
    if ref_pred is not None:
        res["delta_rmse_ci95"] = rmse_diff_ci(tune, pred, ref_pred)
    return res


def leakage_test(tune, games, picks, cols=None) -> dict:
    """Scramble 2023 Week 10 (scores and Yahoo shares) and confirm features for Weeks <= 10 don't move."""
    cols = cols or HISTORY_FEATURES
    s, w = 2023, 10
    g2, p2 = games.copy(), picks.copy()
    gm = (g2.season == s) & (g2.week == w)
    g2.loc[gm, ["home_score", "away_score"]] = g2.loc[gm, ["away_score", "home_score"]].to_numpy() + 7
    pm = (p2.season == s) & (p2.week == w)
    p2.loc[pm, "yahoo_pick_pct"] = p2.loc[pm, "yahoo_pick_pct"].to_numpy()[::-1]
    a, b = add_features(tune, games, picks), add_features(tune, g2, p2)
    upto, after = tune.week <= w, tune.week == w + 1
    unchanged = bool(np.allclose(a.loc[upto, cols], b.loc[upto, cols]))
    moved = bool(all(not np.allclose(a.loc[after, c], b.loc[after, c]) for c in cols))
    if not (unchanged and moved):
        raise AssertionError("history features leak current-week data or ignore history")
    return {"features": list(cols), "perturbed_week": f"{s}-W{w}", "weeks_up_to_it_unchanged": unchanged, "next_week_changed": moved}


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    games, picks = load_raw()
    train = add_features(load_fixed("train"), games, picks)
    tune_rows = load_fixed("tune")
    tune = add_features(tune_rows, games, picks)
    leak = leakage_test(tune_rows, games, picks)

    ref = evaluate(Spec(), train, tune)
    prev = json.loads((OUT_DIR / "cleaning_ablation.json").read_text())["baseline_clean"]["rmse"]
    if not np.isclose(ref["rmse"], prev, atol=1e-10):
        raise AssertionError("reference model does not reproduce the Stage 2a baseline")

    # Part 1a: T1 with its c chosen on 2023.
    t1_grid = [evaluate(Spec(log_c=c), train, tune, ref["_pred"]) for c in LOG_C_GRID]
    best_c = LOG_C_GRID[int(np.argmin([r["rmse"] for r in t1_grid]))]

    candidates = ["T1_log_target", "T2_logit_win_prob"] + list(GROUPS)
    single = {}
    for cand in candidates:
        r = evaluate(apply(Spec(), cand, best_c), train, tune, ref["_pred"])
        single[cand] = r

    # Part 2: forward selection.
    current, cur = Spec(), ref
    rounds, remaining = [], list(candidates)
    while remaining:
        tries = {c: evaluate(apply(current, c, best_c), train, tune, cur["_pred"]) for c in remaining}
        best = min(tries, key=lambda c: (tries[c]["rmse"], tries[c]["rmse_top3"]))
        ok = tries[best]["rmse"] < cur["rmse"] and tries[best]["delta_rmse_ci95"][1] < 0
        rounds.append({"base_spec": current.label(), "base_rmse": cur["rmse"],
                       "base_rmse_top3": cur["rmse_top3"], "base_mae": cur["mae"],
                       "tries": {c: strip(t) for c, t in tries.items()},
                       "chosen": best if ok else None})
        if not ok:
            break
        current, cur = apply(current, best, best_c), tries[best]
        remaining.remove(best)

    # Re-check c for the final selected set (still a 2023-only choice).
    final_c_grid = None
    if current.log_c is not None:
        final_c_grid = {c: strip(evaluate(Spec(current.features, c, current.applied), train, tune, ref["_pred"]))
                        for c in LOG_C_GRID}
        c_star = min(final_c_grid, key=lambda c: final_c_grid[c]["rmse"])
        if c_star != current.log_c:
            current = Spec(current.features, c_star, current.applied)
            cur = evaluate(current, train, tune, ref["_pred"])
    final = evaluate(current, train, tune, ref["_pred"])
    tune_rows.assign(pred=final["_pred"]).to_csv(OUT_DIR / "selected_tune_predictions.csv", index=False,
                                                 float_format="%.6f", lineterminator="\n")

    result = {"eval_rows": "data/processed/tune.csv (2023)", "leakage_test": leak,
              "reference": strip(ref), "t1_c_grid": {str(c): strip(r) for c, r in zip(LOG_C_GRID, t1_grid)},
              "t1_best_c": best_c, "single": {c: strip(r) for c, r in single.items()},
              "forward_selection": rounds, "final_c_grid": final_c_grid and {str(k): v for k, v in final_c_grid.items()},
              "selected": {"applied": list(current.applied), **strip(final)}}
    (OUT_DIR / "feature_measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    write_report(result)
    print(f"selected: {final['spec']}  RMSE {final['rmse']:.4f} (ref {ref['rmse']:.4f})")


def write_report(r: dict) -> None:
    ref = r["reference"]
    fmt = lambda x: f"{x:.4f}"
    L = ["# Stage 2b: transformations and features measured with the linear baseline", "",
         "Generated by `python -m src.stage2_features`. Evaluation rows: 2023 tuning split. Δ = new − baseline; "
         "95% interval from a paired bootstrap over the 18 tuning weeks.", "",
         f"Leakage test: scrambled {r['leakage_test']['perturbed_week']} scores and shares; history features for "
         f"weeks up to it unchanged = {r['leakage_test']['weeks_up_to_it_unchanged']}, next week changed = "
         f"{r['leakage_test']['next_week_changed']}.", "",
         f"Reference baseline `{ref['spec']}`: RMSE {fmt(ref['rmse'])}, top-3 {fmt(ref['rmse_top3'])}, MAE {fmt(ref['mae'])}.", "",
         "## T1 offset c (chosen on 2023)", "", "| c | RMSE | top-3 RMSE | MAE |", "|---|---|---|---|"]
    L += [f"| {c} | {fmt(x['rmse'])} | {fmt(x['rmse_top3'])} | {fmt(x['mae'])} |" for c, x in r["t1_c_grid"].items()]
    L += ["", f"Chosen c = {r['t1_best_c']}.", "",
          "## Part 1: each candidate alone vs the reference", "",
          "| candidate | model | RMSE | Δ RMSE [95% CI] | top-3 RMSE | MAE |", "|---|---|---|---|---|---|"]
    for c, x in r["single"].items():
        ci = x["delta_rmse_ci95"]
        L.append(f"| {c} | `{x['spec']}` | {fmt(x['rmse'])} | {x['rmse'] - ref['rmse']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                 f"{fmt(x['rmse_top3'])} | {fmt(x['mae'])} |")
    L += ["", "## Part 2: forward selection", "",
          "Each round tries every remaining candidate on top of the current set. The best is kept only if RMSE "
          "drops and the 95% interval is entirely below 0.", ""]
    for i, rd in enumerate(r["forward_selection"], 1):
        L += [f"### Round {i}: base `{rd['base_spec']}` (RMSE {fmt(rd['base_rmse'])})", "",
              "| candidate | RMSE | Δ [95% CI] | top-3 RMSE | MAE |", "|---|---|---|---|---|"]
        for c, x in sorted(rd["tries"].items(), key=lambda kv: kv[1]["rmse"]):
            ci = x["delta_rmse_ci95"]
            L.append(f"| {c} | {fmt(x['rmse'])} | {x['rmse'] - rd['base_rmse']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                     f"{fmt(x['rmse_top3'])} | {fmt(x['mae'])} |")
        L += ["", f"Chosen: {rd['chosen'] or 'none, stop'}", ""]
    if r["final_c_grid"]:
        L += ["## c re-checked for the selected set", "", "| c | RMSE |", "|---|---|"]
        L += [f"| {c} | {fmt(x['rmse'])} |" for c, x in r["final_c_grid"].items()]
        L.append("")
    s = r["selected"]
    L += ["## Selected", "", f"`{s['spec']}`: RMSE {fmt(s['rmse'])}, top-3 {fmt(s['rmse_top3'])}, MAE {fmt(s['mae'])}",
          "", "Coefficients: " + ", ".join(f"{k} {v:.4f}" for k, v in s["params"].items())]
    (config.RESULTS_DIR / "stage2_feature_measurements.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
