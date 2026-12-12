"""Full benchmark: all models on 10 repeated group splits + detailed analysis on the main split (seed 42).

Outputs (results/, figures/):
- benchmark_splits.csv      metrics of every model on every split
- benchmark_summary.csv     mean and std over splits, wins against the coursework MLP
- main_split.csv            metrics on the main split
- bootstrap.csv             paired bootstrap 95% CIs for MAE differences on the main split
- errors_by_composition.csv MAE by share of women in the workforce
- feature_importance.csv    grouped permutation importance of the best single model
- figures/*.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpg.data import (BASE_FEATURES, BONUS_SHARE, ENGINEERED, FQ, FULL_FEATURES, ROOT, SIC_COLS,  # noqa: E402
                      TARGET, build_dataset)
from gpg.evaluation import bootstrap_mae_diff, group_split, metrics  # noqa: E402
from gpg.models import make_model  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
SEEDS = list(range(10))
MAIN_SEED = 42

# (label, model name, feature set). The first two rows reproduce the coursework setup exactly.
CONFIGS = [
    ("Baseline (median)", "baseline", BASE_FEATURES),
    ("Linear regression (coursework features)", "linear", BASE_FEATURES),
    ("sklearn MLP (coursework)", "mlp_sklearn", BASE_FEATURES),
    ("Linear regression", "linear", FULL_FEATURES),
    ("sklearn MLP", "mlp_sklearn", FULL_FEATURES),
    ("HistGradientBoosting", "hgb", FULL_FEATURES),
    ("CatBoost", "catboost", FULL_FEATURES),
    ("PyTorch MLP", "mlp_torch", FULL_FEATURES),
    ("Ensemble (PyTorch MLP + CatBoost)", "ensemble", FULL_FEATURES),
]
REFERENCE = "sklearn MLP (coursework)"
FEATURE_GROUPS = {
    "Female share by pay quartile": FQ,
    "Engineered quartile features": [c for c in ENGINEERED if c != "BonusGap"],
    "Bonus shares": BONUS_SHARE + ["BonusGap"],
    "Employer size": ["EmployerSize"],
    "Public sector": ["IsPublicSector"],
    "Industry (SIC)": SIC_COLS,
    "Submitted late": ["SubmittedLate"],
}


def fit_predict(name, features, train, test, seed):
    model = make_model(name, features, seed=seed).fit(train[features], train[TARGET])
    return model, model.predict(test[features])


def repeated_splits(data):
    rows = []
    for seed in SEEDS:
        tr, te = group_split(data, seed)
        train, test = data.iloc[tr], data.iloc[te]
        for label, name, feats in CONFIGS:
            t0 = time.time()
            _, pred = fit_predict(name, feats, train, test, seed)
            rows.append({"seed": seed, "model": label, **metrics(test[TARGET], pred), "fit_s": time.time() - t0})
        print(f"split {seed} done", flush=True)
    return pd.DataFrame(rows)


def summarise(splits):
    order = [c[0] for c in CONFIGS]
    summ = splits.groupby("model")[["MAE", "RMSE", "MedAE", "R2"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    wide = splits.pivot(index="seed", columns="model", values="MAE")
    summ["wins_vs_coursework_mlp"] = [(wide[m] < wide[REFERENCE]).sum() for m in summ.index]
    summ["mean_gain_vs_coursework_mlp"] = [(wide[REFERENCE] - wide[m]).mean() for m in summ.index]
    summ["fit_seconds"] = splits.groupby("model")["fit_s"].mean()
    return summ.loc[order].round(3)


def group_permutation_importance(model, X, y, n_repeats=10, seed=MAIN_SEED):
    rng = np.random.default_rng(seed)
    base = np.mean(np.abs(model.predict(X) - y))
    out = {}
    for gname, cols in FEATURE_GROUPS.items():
        incs = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[cols] = X[cols].iloc[rng.permutation(len(X))].values
            incs.append(np.mean(np.abs(model.predict(Xp) - y)) - base)
        out[gname] = {"mae_increase": np.mean(incs), "std": np.std(incs)}
    return pd.DataFrame(out).T.sort_values("mae_increase", ascending=False).round(3)


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.figsize": (9, 5), "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    data = build_dataset()
    print("Modelling table:", data.shape)

    # 1. Repeated group splits
    splits = repeated_splits(data)
    splits.round(4).to_csv(RES / "benchmark_splits.csv", index=False)
    summary = summarise(splits)
    summary.to_csv(RES / "benchmark_summary.csv")
    print(summary.to_string())

    # 2. Main split: metrics, bootstrap, errors, importance
    tr, te = group_split(data, MAIN_SEED)
    train, test = data.iloc[tr], data.iloc[te]
    y = test[TARGET].to_numpy()
    preds, models = {}, {}
    for label, name, feats in CONFIGS:
        models[label], preds[label] = fit_predict(name, feats, train, test, MAIN_SEED)
    main_tab = pd.DataFrame({k: metrics(y, p) for k, p in preds.items()}).T.round(3)
    main_tab.to_csv(RES / "main_split.csv")
    print(main_tab.to_string())

    pairs = [("Baseline (median)", "Ensemble (PyTorch MLP + CatBoost)"),
             ("Linear regression (coursework features)", "sklearn MLP (coursework)"),
             ("sklearn MLP (coursework)", "CatBoost"),
             ("sklearn MLP (coursework)", "PyTorch MLP"),
             ("sklearn MLP (coursework)", "Ensemble (PyTorch MLP + CatBoost)"),
             ("CatBoost", "Ensemble (PyTorch MLP + CatBoost)")]
    boot = pd.DataFrame([{"model_a": a, "model_b": b,
                          **dict(zip(["mae_a_minus_b", "ci_low", "ci_high"], bootstrap_mae_diff(y, preds[a], preds[b])))}
                         for a, b in pairs]).round(3)
    boot.to_csv(RES / "bootstrap.csv", index=False)
    print(boot.to_string(index=False))

    share = test[FQ].mean(axis=1)
    bins = pd.cut(share, [0, 10, 30, 70, 90, 100], include_lowest=True,
                  labels=["<10% women", "10-30%", "30-70%", "70-90%", ">90% women"])
    comp = pd.DataFrame({"n": test.groupby(bins, observed=True).size()})
    for label in ["Baseline (median)", "sklearn MLP (coursework)", "Ensemble (PyTorch MLP + CatBoost)"]:
        comp[f"MAE {label}"] = pd.Series(np.abs(y - preds[label]), index=test.index).groupby(bins, observed=True).mean()
    comp.round(2).to_csv(RES / "errors_by_composition.csv")
    print(comp.round(2).to_string())

    imp = group_permutation_importance(models["CatBoost"], test[FULL_FEATURES], y)
    imp.to_csv(RES / "feature_importance.csv")
    print(imp.to_string())

    # Largest disagreements between the report and the model: candidates for a data-quality check
    ens = preds["Ensemble (PyTorch MLP + CatBoost)"]
    audit = test.assign(predicted=ens, residual=y - ens)[["EmployerName", TARGET, "DiffMeanHourlyPercent",
                                                          "predicted", "residual"] + FQ]
    audit.reindex(audit["residual"].abs().sort_values(ascending=False).index).head(20).round(1) \
        .to_csv(RES / "largest_residuals.csv", index=False)

    # Figures
    order = [c[0] for c in CONFIGS][1:]
    wide = splits.pivot(index="seed", columns="model", values="MAE")[order]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([wide[m] for m in order], orientation="horizontal", widths=0.5)
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.set_xlabel("Test MAE, percentage points (10 group splits)")
    ax.set_title("Model comparison on 10 repeated 80/20 group splits")
    plt.tight_layout()
    plt.savefig(FIG / "mae_by_model.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, label in zip(axes, ["sklearn MLP (coursework)", "Ensemble (PyTorch MLP + CatBoost)"]):
        ax.scatter(y, preds[label], s=6, alpha=0.35)
        ax.plot([-60, 80], [-60, 80], color="red", lw=1)
        ax.set_xlim(-60, 80)
        ax.set_ylim(-60, 80)
        m = metrics(y, preds[label])
        ax.set_title(f"{label}\nMAE {m['MAE']:.2f}, R2 {m['R2']:.3f}")
        ax.set_xlabel("Actual median hourly gap, %")
    axes[0].set_ylabel("Predicted, %")
    plt.tight_layout()
    plt.savefig(FIG / "pred_vs_actual.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(imp.index[::-1], imp["mae_increase"][::-1], xerr=imp["std"][::-1])
    ax.set_xlabel("MAE increase when the group is shuffled, p.p.")
    ax.set_title("Grouped permutation importance (CatBoost, main split)")
    plt.tight_layout()
    plt.savefig(FIG / "feature_importance.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
