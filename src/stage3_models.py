"""Stage 3: model changes M1-M4, each measured against the model in force, on the 2023 tuning rows.

M1  within-week softmax regression (squared-error vs cross-entropy fit, chosen on 2023)
M2  forward selection of interactions and previously rejected features under the softmax fit
M3  availability feature (share of alive entries that already used the team) in place of prior usage
M4  gradient-boosted trees on all candidate features, hyperparameters chosen on 2023

Keep rule: 2023 RMSE drops and the week-bootstrap 95% interval for the difference lies entirely below 0.

Usage (from the repo root):
    python -m src.stage3_models
"""
from __future__ import annotations

import itertools
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config
from .build_dataset import load_raw
from .evaluate import TARGET, rmse_diff_ci, score, to_weekly_shares
from .features import GROUPS_STAGE3, add_features
from .models import LinearShareModel
from .softmax import SoftmaxShareModel
from .stage2_cleaning import load_fixed
from .stage2_features import leakage_test

OUT_DIR = config.RESULTS_DIR / "stage3"
REFERENCE = (["win_prob", "prior_usage", "season_frac"], 0.05)   # selected in Stage 2
HISTORY = ["prior_usage", "win_pct_prior", "used_frac", "log_avail", "log_avail_noelim"]
TREE_FEATURES = ["win_prob", "logit_win_prob", "win_prob_rank", "win_prob_gap", "prior_usage", "used_frac",
                 "log_avail", "log_avail_noelim", "season_frac", "is_home", "is_neutral", "is_div_game",
                 "is_thursday", "is_monday", "win_pct_prior"]
TREE_GRID = {"learning_rate": [0.03, 0.1], "max_iter": [200, 500],
             "max_leaf_nodes": [15, 31], "min_samples_leaf": [20, 50]}


class TreeShareModel:
    def __init__(self, features, **params):
        self.features, self.params_ = list(features), params

    @property
    def name(self):
        return "hist_gbt " + json.dumps(self.params_, sort_keys=True)

    def fit(self, train):
        self.model_ = HistGradientBoostingRegressor(random_state=0, **self.params_).fit(
            train[self.features], train[TARGET])
        return self

    def predict(self, df):
        return to_weekly_shares(df, self.model_.predict(df[self.features]))

    def params(self):
        return dict(self.params_)


def run(model, train, tune, base_pred=None):
    model.fit(train)
    pred = model.predict(tune)
    r = score(tune, pred)
    r.update({"model": model.name, "params": model.params(), "_pred": pred})
    if hasattr(model, "converged_"):
        r["converged"] = model.converged_
    if base_pred is not None:
        r["delta_rmse_ci95"] = rmse_diff_ci(tune, pred, base_pred)
    return r


def accept(new, cur):
    return new["rmse"] < cur["rmse"] and new["delta_rmse_ci95"][1] < 0


def strip(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    games, picks = load_raw()
    train = add_features(load_fixed("train"), games, picks)
    tune_rows = load_fixed("tune")
    tune = add_features(tune_rows, games, picks)
    leak = leakage_test(tune_rows, games, picks, HISTORY)

    ref = run(LinearShareModel(*REFERENCE), train, tune)
    if not np.isclose(ref["rmse"], 4.849291, atol=1e-5):
        raise AssertionError(f"reference does not reproduce Stage 2 (got {ref['rmse']})")
    steps = []  # every logged comparison
    cur, cur_model = ref, ("linear", REFERENCE)

    def log(step, change, new, base, kept, extra=None):
        steps.append({"step": step, "change": change, "base_rmse": base["rmse"], "base_rmse_top3": base["rmse_top3"],
                      "base_mae": base["mae"], **strip(new), "kept": kept, **(extra or {})})

    # M1: softmax. season_frac is constant within a week, so it drops out of a softmax.
    m1_feats = ["win_prob", "prior_usage"]
    m1 = {loss: run(SoftmaxShareModel(m1_feats, loss), train, tune, ref["_pred"]) for loss in ("ce", "se")}
    for loss, r in m1.items():
        log(f"M1_{loss}", f"softmax ({'squared error' if loss == 'se' else 'cross-entropy'} fit) ~ win_prob + prior_usage",
            r, ref, False)
    best_loss = min(m1, key=lambda k: m1[k]["rmse"])
    if accept(m1[best_loss], cur):
        steps[-2 if best_loss == "ce" else -1]["kept"] = True
        cur, cur_model = m1[best_loss], ("softmax", (m1_feats, best_loss))

    # M2: forward selection under the softmax fit (only if M1 was kept).
    m2_rounds = []
    if cur_model[0] == "softmax":
        feats, loss = list(cur_model[1][0]), cur_model[1][1]
        remaining = list(GROUPS_STAGE3)
        while remaining:
            tries = {g: run(SoftmaxShareModel(feats + GROUPS_STAGE3[g], loss), train, tune, cur["_pred"])
                     for g in remaining}
            best = min(tries, key=lambda g: (tries[g]["rmse"], tries[g]["rmse_top3"]))
            ok = accept(tries[best], cur)
            m2_rounds.append({"base": " + ".join(feats), "base_rmse": cur["rmse"],
                              "tries": {g: strip(t) for g, t in tries.items()}, "chosen": best if ok else None})
            log(f"M2_round{len(m2_rounds)}", f"add {best}", tries[best], cur, ok)
            if not ok:
                break
            feats += GROUPS_STAGE3[best]
            remaining.remove(best)
            cur, cur_model = tries[best], ("softmax", (list(feats), loss))

    # M3: availability in place of (or alongside) prior usage.
    m3 = {}
    if cur_model[0] == "softmax":
        feats, loss = cur_model[1]
        variants = {
            "replace_with_log_avail": [("log_avail" if f == "prior_usage" else f) for f in feats],
            "replace_with_log_avail_noelim": [("log_avail_noelim" if f == "prior_usage" else f) for f in feats],
            "add_log_avail": feats + ["log_avail"],
        }
        m3 = {k: run(SoftmaxShareModel(v, loss), train, tune, cur["_pred"]) for k, v in variants.items()}
        best = min(m3, key=lambda k: m3[k]["rmse"])
        ok = accept(m3[best], cur)
        for k, r in m3.items():
            log(f"M3_{k}", k.replace("_", " "), r, cur, ok and k == best)
        if ok:
            cur, cur_model = m3[best], ("softmax", (variants[best], loss))

    # M4: gradient-boosted trees, grid chosen on 2023.
    grid = []
    for vals in itertools.product(*TREE_GRID.values()):
        params = dict(zip(TREE_GRID, vals))
        grid.append(run(TreeShareModel(TREE_FEATURES, **params), train, tune, cur["_pred"]))
    best_tree = min(grid, key=lambda r: r["rmse"])
    ok = accept(best_tree, cur)
    log("M4_hist_gbt", "gradient-boosted trees (best of 16 settings)", best_tree, cur, ok)
    if ok:
        cur, cur_model = best_tree, ("tree", best_tree["params"])

    tune_rows.assign(pred=cur["_pred"]).to_csv(OUT_DIR / "selected_tune_predictions.csv", index=False,
                                              float_format="%.6f", lineterminator="\n")
    result = {"eval_rows": "data/processed/tune.csv (2023)", "leakage_test": leak, "reference": strip(ref),
              "steps": steps, "m2_rounds": m2_rounds, "tree_grid": [strip(r) for r in grid],
              "selected": {"kind": cur_model[0], "spec": cur_model[1], **strip(cur)}}
    (OUT_DIR / "model_measurements.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    write_report(result)
    print(f"selected: {cur['model']}  RMSE {cur['rmse']:.4f} (Stage 2 reference {ref['rmse']:.4f})")


def write_report(r):
    f4 = lambda x: f"{x:.4f}"
    ref = r["reference"]
    L = ["# Stage 3: model changes measured on the 2023 tuning rows", "",
         "Generated by `python -m src.stage3_models`. Δ = new − base (the model in force at that step); "
         "95% interval from a paired bootstrap over the 18 tuning weeks.", "",
         f"Leakage test on {', '.join(r['leakage_test']['features'])}: weeks up to "
         f"{r['leakage_test']['perturbed_week']} unchanged = {r['leakage_test']['weeks_up_to_it_unchanged']}, "
         f"next week changed = {r['leakage_test']['next_week_changed']}.", "",
         f"Stage 2 reference `{ref['model']}`: RMSE {f4(ref['rmse'])}, top-3 {f4(ref['rmse_top3'])}, MAE {f4(ref['mae'])}.", "",
         "## Steps", "", "| step | change | base RMSE | new RMSE | Δ [95% CI] | top-3 (base → new) | MAE (base → new) | kept |",
         "|---|---|---|---|---|---|---|---|"]
    for s in r["steps"]:
        ci = s["delta_rmse_ci95"]
        L.append(f"| {s['step']} | {s['change']} | {f4(s['base_rmse'])} | {f4(s['rmse'])} | "
                 f"{s['rmse'] - s['base_rmse']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                 f"{f4(s['base_rmse_top3'])} → {f4(s['rmse_top3'])} | {f4(s['base_mae'])} → {f4(s['mae'])} | "
                 f"{'yes' if s['kept'] else 'no'} |")
    for i, rd in enumerate(r["m2_rounds"], 1):
        L += ["", f"### M2 round {i}: base `{rd['base']}` (RMSE {f4(rd['base_rmse'])})", "",
              "| candidate | RMSE | Δ [95% CI] | top-3 RMSE |", "|---|---|---|---|"]
        for g, t in sorted(rd["tries"].items(), key=lambda kv: kv[1]["rmse"]):
            ci = t["delta_rmse_ci95"]
            L.append(f"| {g} | {f4(t['rmse'])} | {t['rmse'] - rd['base_rmse']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {f4(t['rmse_top3'])} |")
        L.append(f"\nChosen: {rd['chosen'] or 'none, stop'}")
    L += ["", "## M4 grid", "", "| settings | RMSE | top-3 RMSE |", "|---|---|---|"]
    L += [f"| `{json.dumps(t['params'], sort_keys=True)}` | {f4(t['rmse'])} | {f4(t['rmse_top3'])} |"
          for t in sorted(r["tree_grid"], key=lambda t: t["rmse"])]
    s = r["selected"]
    L += ["", "## Selected", "", f"`{s['model']}`: RMSE {f4(s['rmse'])}, top-3 {f4(s['rmse_top3'])}, MAE {f4(s['mae'])}", "",
          "Coefficients / settings: " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                                 for k, v in s["params"].items())]
    (config.RESULTS_DIR / "stage3_model_measurements.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
