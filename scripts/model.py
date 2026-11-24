"""Train the mask-quality scorer on one site (P) and score every collection, incl. shifted ones (Q).

    python scripts/model.py [--features outputs/features.csv] [--dice outputs/dice_scores.csv]
                            [--dice-cutoff 0.9] [--seed 0] [--train-site ISPY2] [--out-dir outputs/model]
                            [--alpha 0.1]

y = 1 (bad mask) if Dice < cutoff, else 0. S(x) = predicted probability of "bad".
Pipeline: median imputer -> StandardScaler -> PCA(k) -> LogisticRegression, fitted on the
train-site TRAIN split only; k is chosen on the train-site VALIDATION split by ROC AUC.
The other collections are never used for training or tuning, only scored.

Error definitions (positive class = bad mask, threshold 0.5):
    Type 1 error = share of bad masks accepted  = FN / (#bad)
    Type 2 error = share of good masks rejected = FP / (#good)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUTPUT_DIR  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402

PCA_CANDIDATES = (2, 5, 10, 15, 20)
THRESHOLD = 0.5
GOOD_COLOR, BAD_COLOR = "#1f77b4", "#d62728"


# --------------------------------------------------------------------------- data
def load_table(features_csv: Path, dice_csv: Path, cutoff: float) -> pd.DataFrame:
    feats = pd.read_csv(features_csv)
    dice = pd.read_csv(dice_csv)[["patient_id", "dice"]]
    missing = [c for c in FEATURE_NAMES if c not in feats.columns]
    if missing:
        raise SystemExit(f"{features_csv} is missing feature columns: {missing}")

    df = feats.merge(dice, on="patient_id", how="inner")
    n_no_dice = df["dice"].isna().sum()
    if n_no_dice:
        print(f"Dropping {n_no_dice} case(s) without a Dice score")
        df = df[df["dice"].notna()]
    collection = df["dataset"] if "dataset" in df else pd.Series(np.nan, index=df.index)
    df["collection"] = collection.fillna(df["patient_id"].str.split("_").str[0])
    df["y"] = (df["dice"] < cutoff).astype(int)
    return df.reset_index(drop=True)


def build_pipeline(n_components: int, seed: int) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # features are NaN for empty masks
        ("scale", StandardScaler()),                    # before PCA, so volume etc. don't dominate
        ("pca", PCA(n_components=n_components, random_state=seed)),
        ("clf", LogisticRegression(max_iter=5000)),
    ])


# --------------------------------------------------------------------------- metrics
def metrics(y: np.ndarray, s: np.ndarray, threshold: float = THRESHOLD) -> dict:
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n_bad, n_good = tp + fn, tn + fp
    return {
        "n": int(len(y)), "n_bad": int(n_bad), "n_good": int(n_good),
        "auc": float(roc_auc_score(y, s)) if 0 < n_bad < len(y) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "type1_bad_accepted": fn / n_bad if n_bad else float("nan"),
        "type2_good_rejected": fp / n_good if n_good else float("nan"),
        "accuracy": (tp + tn) / len(y),
    }


def print_metrics(name: str, m: dict) -> None:
    print(f"\n[{name}] n={m['n']} (bad={m['n_bad']}, good={m['n_good']})")
    print(f"  ROC AUC                         : {m['auc']:.3f}")
    print(f"  Confusion @ {THRESHOLD} (rows=true good/bad, cols=pred good/bad):")
    print(f"      [[{m['tn']:4d} {m['fp']:4d}]\n       [{m['fn']:4d} {m['tp']:4d}]]")
    print(f"  Type 1 error (bad accepted)     : {m['type1_bad_accepted']:.3f}")
    print(f"  Type 2 error (good rejected)    : {m['type2_good_rejected']:.3f}")
    print(f"  Accuracy                        : {m['accuracy']:.3f}")


# --------------------------------------------------------------------------- plots
def plot_evaluation(name: str, y: np.ndarray, s: np.ndarray, m: dict, out: Path) -> None:
    """ROC curve, confusion matrix at 0.5, and S(x) histogram for good vs bad."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    if not np.isnan(m["auc"]):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=BAD_COLOR, lw=2, label=f"AUC = {m['auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set(xlabel="False positive rate (good rejected)", ylabel="True positive rate (bad caught)",
           title="ROC curve", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right")

    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ConfusionMatrixDisplay(cm, display_labels=["good", "bad"]).plot(ax=axes[1], colorbar=False, cmap="Blues")
    axes[1].set_title(f"Confusion @ {THRESHOLD}\nType 1 (bad accepted) = {m['type1_bad_accepted']:.2f} · "
                      f"Type 2 (good rejected) = {m['type2_good_rejected']:.2f}", fontsize=10)

    ax = axes[2]
    bins = np.linspace(0, 1, 26)
    ax.hist(s[y == 0], bins=bins, alpha=0.6, color=GOOD_COLOR, label=f"good (n={m['n_good']})")
    ax.hist(s[y == 1], bins=bins, alpha=0.6, color=BAD_COLOR, label=f"bad (n={m['n_bad']})")
    ax.axvline(THRESHOLD, color="k", ls="--", lw=1)
    ax.set(xlabel="S(x) = P(bad)", ylabel="cases", title="Score distribution")
    ax.legend()

    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_sigmoid(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, out: Path) -> None:
    """Predicted probability vs linear score w·z + b on the train set, with the fitted sigmoid."""
    z = pipe[:-1].transform(X)
    clf = pipe.named_steps["clf"]
    lin = clf.decision_function(z)
    prob = clf.predict_proba(z)[:, 1]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    t = np.linspace(lin.min() - 0.5, lin.max() + 0.5, 400)
    ax.plot(t, 1 / (1 + np.exp(-t)), color="k", lw=1.5, label="sigmoid(w·z + b)")
    rng = np.random.default_rng(0)
    for label, color, name in ((0, GOOD_COLOR, "good"), (1, BAD_COLOR, "bad")):
        sel = y == label
        # small vertical jitter at the true label so overlapping points stay visible
        ax.scatter(lin[sel], prob[sel], s=12, alpha=0.6, color=color, label=f"{name}: P(bad)")
        ax.scatter(lin[sel], label + rng.uniform(-0.03, 0.03, sel.sum()), s=6, alpha=0.3,
                   color=color, marker="|")
    ax.axhline(THRESHOLD, color="gray", ls="--", lw=1)
    ax.set(xlabel="linear score w·z + b", ylabel="P(bad)", title="Logistic regression on train (ticks = true label)")
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_explained_variance(pipe: Pipeline, out: Path) -> None:
    ev = pipe.named_steps["pca"].explained_variance_ratio_
    k = np.arange(1, len(ev) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(k, ev, color=GOOD_COLOR, label="per component")
    ax.plot(k, np.cumsum(ev), "o-", color="k", label="cumulative")
    ax.set(xlabel="PCA component", ylabel="explained variance ratio", title="PCA explained variance (train)",
           xticks=k, ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_val_auc(results: dict[int, float], best: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ks = list(results)
    ax.plot(ks, [results[k] for k in ks], "o-", color="k")
    ax.scatter([best], [results[best]], s=80, color=BAD_COLOR, zorder=3, label=f"chosen k = {best}")
    ax.set(xlabel="PCA components", ylabel="validation ROC AUC", title="Model selection", xticks=ks)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_shift_histograms(ref_name: str, ref_scores: np.ndarray, shifted: dict[str, np.ndarray], out: Path) -> None:
    """S(x) of bad masks per shifted collection, each panel overlaid on the train-site test set."""
    names = list(shifted)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False, sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, name in zip(axes[0], names):
        ax.hist(ref_scores, bins=bins, density=True, alpha=0.5, color="gray",
                label=f"{ref_name} test (n={len(ref_scores)})")
        ax.hist(shifted[name], bins=bins, density=True, alpha=0.6, color=BAD_COLOR,
                label=f"{name} (n={len(shifted[name])})")
        ax.axvline(THRESHOLD, color="k", ls="--", lw=1)
        accepted = np.mean(shifted[name] < THRESHOLD) if len(shifted[name]) else float("nan")
        ax.set(title=f"{name}: bad masks accepted = {accepted:.2f}", xlabel="S(x) = P(bad)")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("density")
    fig.suptitle("S(x) of BAD masks: shifted collections vs train-site test")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- threshold sweep
T_GRID = np.round(np.linspace(0, 1, 101), 2)


def sweep(y: np.ndarray, s: np.ndarray, ts: np.ndarray = T_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Type 1 (bad with S <= t, accepted) and Type 2 (good with S > t, rejected) for every t."""
    bad, good = s[y == 1], s[y == 0]
    t1 = np.array([np.mean(bad <= t) for t in ts]) if len(bad) else np.full(len(ts), np.nan)
    t2 = np.array([np.mean(good > t) for t in ts]) if len(good) else np.full(len(ts), np.nan)
    return t1, t2


def largest_t_below(type1: np.ndarray, alpha: float, ts: np.ndarray = T_GRID) -> float:
    """Largest grid t with Type 1 <= alpha (NaN if none)."""
    ok = np.flatnonzero(type1 <= alpha)
    return float(ts[ok[-1]]) if len(ok) else float("nan")


def value_at(curve: np.ndarray, t: float, ts: np.ndarray = T_GRID) -> float:
    return float("nan") if np.isnan(t) else float(curve[np.argmin(np.abs(ts - t))])


def plot_threshold_sweep(sweeps: dict, table: pd.DataFrame, alpha: float, out: Path) -> None:
    names = list(sweeps)
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4), squeeze=False, sharey=True)
    for ax, name in zip(axes[0], names):
        t1, t2 = sweeps[name]
        row = table.set_index("collection").loc[name]
        ax.plot(T_GRID, t1, color=BAD_COLOR, lw=2, label="Type 1 (bad accepted)")
        ax.plot(T_GRID, t2, color=GOOD_COLOR, lw=2, label="Type 2 (good rejected)")
        ax.axhline(alpha, color="k", ls="--", lw=1, label=f"alpha = {alpha}")
        if not np.isnan(row["t_P"]):
            ax.axvline(row["t_P"], color="gray", ls=":", lw=1.5, label=f"t_P = {row['t_P']:.2f}")
        if not np.isnan(row["t_oracle"]):
            ax.axvline(row["t_oracle"], color="purple", ls="-.", lw=1, label=f"t_oracle = {row['t_oracle']:.2f}")
        ax.set(title=f"{name}\nType 1 @ t_P = {row['type1_at_t_P']:.2f}", xlabel="threshold t",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=7, loc="center right")
    axes[0][0].set_ylabel("error rate")
    fig.suptitle("Threshold sweep: accept if S(x) <= t")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=OUTPUT_DIR / "features.csv")
    parser.add_argument("--dice", type=Path, default=OUTPUT_DIR / "dice_scores.csv")
    parser.add_argument("--dice-cutoff", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-site", default="ISPY2")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "model")
    parser.add_argument("--alpha", type=float, default=0.1, help="target Type 1 error for the threshold sweep")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. X, y
    df = load_table(args.features, args.dice, args.dice_cutoff)
    X, y = df[FEATURE_NAMES], df["y"].to_numpy()
    print(f"{len(df)} cases, Dice cutoff {args.dice_cutoff}:")
    print(df.groupby("collection")["y"].agg(n="size", n_bad="sum", frac_bad="mean").round(3).to_string())

    # 2. train-site split 60/20/20, stratified
    p_idx = df.index[df["collection"] == args.train_site].to_numpy()
    if len(p_idx) == 0:
        raise SystemExit(f"No cases for --train-site {args.train_site}; collections: {sorted(df['collection'].unique())}")
    tr_idx, rest = train_test_split(p_idx, test_size=0.4, stratify=y[p_idx], random_state=args.seed)
    va_idx, te_idx = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=args.seed)
    df["split"] = "shift"
    df.loc[tr_idx, "split"], df.loc[va_idx, "split"], df.loc[te_idx, "split"] = "train", "val", "test"
    print(f"\n{args.train_site}: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

    # 3–4. choose PCA k on validation, refit on train
    val_auc = {}
    for k in PCA_CANDIDATES:
        pipe = build_pipeline(k, args.seed).fit(X.loc[tr_idx], y[tr_idx])
        val_auc[k] = roc_auc_score(y[va_idx], pipe.predict_proba(X.loc[va_idx])[:, 1])
        print(f"  PCA k={k:2d}: validation AUC = {val_auc[k]:.4f}")
    best_k = max(val_auc, key=val_auc.get)
    print(f"  -> chosen k = {best_k}")
    pipe = build_pipeline(best_k, args.seed).fit(X.loc[tr_idx], y[tr_idx])
    joblib.dump(pipe, args.out_dir / "scorer.joblib")

    # 5. score every case
    df["score"] = pipe.predict_proba(X)[:, 1]
    df[["patient_id", "collection", "split", "dice", "y", "score"]].to_csv(args.out_dir / "scores.csv", index=False)

    # 6–7. train-site test and train
    all_metrics = {}
    for split_name, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        name = f"{args.train_site} {split_name}"
        m = all_metrics[name] = metrics(y[idx], df.loc[idx, "score"].to_numpy())
        print_metrics(name, m)
        if split_name != "val":
            plot_evaluation(name, y[idx], df.loc[idx, "score"].to_numpy(), m,
                            args.out_dir / f"{args.train_site.lower()}_{split_name}_evaluation.png")
    tr, te = all_metrics[f"{args.train_site} train"], all_metrics[f"{args.train_site} test"]
    print(f"\nOverfitting check: AUC train {tr['auc']:.3f} vs test {te['auc']:.3f} "
          f"(gap {tr['auc'] - te['auc']:+.3f})")
    plot_sigmoid(pipe, X.loc[tr_idx], y[tr_idx], args.out_dir / "train_sigmoid.png")
    plot_explained_variance(pipe, args.out_dir / "pca_explained_variance.png")
    plot_val_auc(val_auc, best_k, args.out_dir / "pca_validation_auc.png")

    # 8. shifted collections
    shifted_bad = {}
    for coll in sorted(c for c in df["collection"].unique() if c != args.train_site):
        sel = (df["collection"] == coll).to_numpy()
        m = all_metrics[coll] = metrics(y[sel], df.loc[sel, "score"].to_numpy())
        print_metrics(f"{coll} (shift)", m)
        shifted_bad[coll] = df.loc[sel & (y == 1), "score"].to_numpy()
    if shifted_bad:
        ref = df.loc[te_idx][df.loc[te_idx, "y"] == 1]["score"].to_numpy()
        plot_shift_histograms(args.train_site, ref, shifted_bad, args.out_dir / "shift_bad_score_histograms.png")

    # 9. threshold sweep: train-site test set and each shifted collection
    groups = {f"{args.train_site} test": te_idx}
    for coll in sorted(c for c in df["collection"].unique() if c != args.train_site):
        groups[coll] = df.index[df["collection"] == coll].to_numpy()
    sweeps = {name: sweep(y[idx], df.loc[idx, "score"].to_numpy()) for name, idx in groups.items()}

    ref_name = f"{args.train_site} test"
    t_p = largest_t_below(sweeps[ref_name][0], args.alpha)
    rows = []
    for name, (t1, t2) in sweeps.items():
        t_or = largest_t_below(t1, args.alpha)
        rows.append({
            "collection": name,
            "n_bad": int(y[groups[name]].sum()), "n_good": int((1 - y[groups[name]]).sum()),
            "t_P": t_p, "type1_at_t_P": value_at(t1, t_p), "type2_at_t_P": value_at(t2, t_p),
            "t_oracle": t_or, "type2_at_t_oracle": value_at(t2, t_or),
        })
    table = pd.DataFrame(rows)
    table.to_csv(args.out_dir / "threshold_table.csv", index=False)
    print(f"\nThreshold sweep (alpha = {args.alpha}; t_P chosen on {ref_name}):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    plot_threshold_sweep(sweeps, table, args.alpha, args.out_dir / "threshold_sweep.png")

    pd.DataFrame(all_metrics).T.to_csv(args.out_dir / "metrics.csv")
    with open(args.out_dir / "model_selection.json", "w") as f:
        json.dump({"val_auc": val_auc, "best_k": best_k, "dice_cutoff": args.dice_cutoff,
                   "seed": args.seed, "train_site": args.train_site}, f, indent=2)
    print(f"\nSaved model, scores, metrics and plots to {args.out_dir}")


if __name__ == "__main__":
    main()
