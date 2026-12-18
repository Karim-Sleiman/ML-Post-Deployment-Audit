"""Three extra experiments for the paper (step 7). Reuses the existing pipeline unchanged.

    python experiments_extra.py [--jobs 16]

Setting (unless an experiment says otherwise): Dice rule (bad_dice = 1 is the failed class,
NP class 0), alpha = 0.1, delta = 0.05, the same 500 ISPY2 splits (splits.split_ispy2,
seeds 0..499), scorer refit on each split's ISPY2 train (scorer.fit / scorer.score,
S = P(good), accept if S > t), umbrella threshold t = T(k*) (umbrella.umbrella_threshold).

Experiment 1  Domain shift and Proposition 4.1 (paper numbering; Proposition 3.2 in the repo):
              Delta = KS(ISPY2-test class-0 scores, site class-0 scores); check site Type I <=
              min(alpha + Delta, 1); adapted threshold with alpha' = alpha - Delta when alpha' > 0
              and n_cal_class0 >= n_min(alpha', delta). Delta uses the site labels: a check of
              the bound, not a deployable method.
Experiment 2  Random-score baseline: S replaced by i.i.d. Uniform(0, 1) scores
              (np.random.default_rng(100_000 + seed)), umbrella on the same calibration class-0
              samples, evaluated on ISPY2 test.
Experiment 3  Sweep over alpha in {0.01, 0.05, 0.1, 0.2}, delta = 0.05, on ISPY2.

Outputs: outputs/experiments_extra/ (tables as CSV + LaTeX, figures as PNG + PDF, per-split CSVs,
summary.md) and outputs/experiments_extra/review/ (workbook, README.md).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402
from run_audit import boxes, expected_violation  # noqa: E402
from umbrella import (  # noqa: E402
    METHOD_COLORS, error_rates, fixed_threshold, n_min, naive_threshold, umbrella_threshold,
)

RULE = "bad_dice"
ALPHA, DELTA = 0.1, 0.05
N_SPLITS = 500
SHIFT_SITES = ("DUKE", "ISPY1", "NACT")
SWEEP_ALPHAS = (0.01, 0.05, 0.1, 0.2)
RANDOM_SEED_OFFSET = 100_000
OUT_DIR = OUTPUT_DIR / "experiments_extra"
REVIEW_DIR = OUT_DIR / "review"
AUDIT_PER_SEED = OUTPUT_DIR / "audit" / "per_seed.csv"
SITE_COLORS = {"DUKE": "#1f77b4", "ISPY1": "#d62728", "NACT": "#9467bd"}
COLORS = {**METHOD_COLORS, "random": "#9467bd", "original": "#d62728", "adapted": "#2ca02c"}
DPI = 150
SETTING = f"Dice rule (DSC $<$ 0.9 = failed), $\\alpha = {ALPHA}$, $\\delta = {DELTA}$, {N_SPLITS} splits"


# --------------------------------------------------------------------------- per split
def run_split(seed: int, df: pd.DataFrame, rule: str = RULE, scorer: str = "logistic") -> dict[str, list[dict]]:
    """rule and scorer options are used by scorers.py; the defaults are this script's setting."""
    from scorer import fit, score
    from splits import split_column, split_ispy2

    d = df.dropna(subset=[rule]).reset_index(drop=True)
    split = split_column(d, split_ispy2(d, rule, seed)).to_numpy()
    s = score(fit(d[split == "train"], rule, scorer), d)
    y = d[rule].astype(int).to_numpy()                       # 1 = failed (NP class 0)
    coll = d["collection"].to_numpy()
    cal, test = split == "calibration", split == "test"
    cal_bad = s[cal & (y == 1)]
    test_bad = s[test & (y == 1)]
    th = umbrella_threshold(cal_bad, ALPHA, DELTA)
    out = {"exp1": [], "exp2": [], "exp3": []}

    # Experiment 1
    for site in SHIFT_SITES:
        m = coll == site
        delta_ks = float(ks_2samp(test_bad, s[m & (y == 1)]).statistic)
        e = error_rates(s[m], y[m], th.t)
        a2 = ALPHA - delta_ks
        row = {"seed": seed, "site": site, "t": th.t, "n_cal_class0": len(cal_bad), "delta": delta_ks,
               "alpha_plus_delta": min(ALPHA + delta_ks, 1.0), "type1": e["type1"], "type2": e["type2"],
               "failed_among_accepted": e["bad_among_accepted"],
               "bound_holds": bool(e["type1"] <= min(ALPHA + delta_ks, 1.0)) if th.t is not None else None,
               "alpha_adapted": a2, "n_min_adapted": n_min(a2, DELTA) if a2 > 0 else None,
               "adapted_exists": False, "t_adapted": None, "type1_adapted": math.nan, "type2_adapted": math.nan}
        if a2 > 0 and len(cal_bad) >= n_min(a2, DELTA):
            th2 = umbrella_threshold(cal_bad, a2, DELTA)
            e2 = error_rates(s[m], y[m], th2.t)
            row.update(adapted_exists=True, t_adapted=th2.t, type1_adapted=e2["type1"], type2_adapted=e2["type2"])
        out["exp1"].append(row)

    # Experiment 2: the existing three thresholds and the random-score baseline, on ISPY2 test
    r = np.random.default_rng(RANDOM_SEED_OFFSET + seed).random(len(d))
    for method, scores, thr in (
            ("umbrella", s, th), ("naive", s, naive_threshold(cal_bad, ALPHA)), ("fixed", s, fixed_threshold(cal_bad)),
            ("random", r, umbrella_threshold(r[cal & (y == 1)], ALPHA, DELTA))):
        e = error_rates(scores[test], y[test], thr.t)
        out["exp2"].append({"seed": seed, "method": method, "t": thr.t, "certified": thr.t is not None,
                            "n_cal_class0": len(cal_bad), "n_test_class0": e["n_bad"], "type1": e["type1"],
                            "type2": e["type2"], "failed_among_accepted": e["bad_among_accepted"]})

    # Experiment 3
    for alpha in SWEEP_ALPHAS:
        tha = umbrella_threshold(cal_bad, alpha, DELTA)
        e = error_rates(s[test], y[test], tha.t)
        out["exp3"].append({"seed": seed, "alpha": alpha, "n_min": n_min(alpha, DELTA), "n_cal_class0": len(cal_bad),
                            "certified": tha.t is not None, "t": tha.t, "type1": e["type1"], "type2": e["type2"],
                            "n_test_class0": e["n_bad"]})
    return out


# --------------------------------------------------------------------------- tables
def mean_or_nan(x) -> float:
    x = pd.Series(x, dtype=float).dropna()
    return float(x.mean()) if len(x) else math.nan


def table1(e1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for site in SHIFT_SITES:
        g = e1[e1.site == site]
        c = g[g.t.notna()]
        a = g[g.adapted_exists]
        rows.append({"Site": site, "Delta mean": g.delta.mean(), "Delta P5": g.delta.quantile(0.05),
                     "Delta P95": g.delta.quantile(0.95), "Type I (original t)": c.type1.mean(),
                     "Violation (original t)": (c.type1 > ALPHA).mean(),
                     "Type I <= alpha + Delta (share)": c.bound_holds.astype(float).mean(),
                     "Adapted t exists (share)": g.adapted_exists.mean(),
                     "Type I (adapted t)": mean_or_nan(a.type1_adapted), "Type II (adapted t)": mean_or_nan(a.type2_adapted),
                     "Violation (adapted t)": (a.type1_adapted > ALPHA).mean() if len(a) else math.nan})
    return pd.DataFrame(rows)


def table2(e2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in ("umbrella", "naive", "fixed", "random"):
        g = e2[(e2.method == method) & e2.certified]
        noise = (expected_violation(int(g.n_cal_class0.median()), int(g.n_test_class0.median()), ALPHA, DELTA,
                                    "naive" if method == "naive" else "umbrella")
                 if method != "fixed" else math.nan)
        rows.append({"Threshold": method.capitalize(), "Violation": (g.type1 > ALPHA).mean(), "Noise only": noise,
                     "Type I": g.type1.mean(), "Type II": g.type2.mean(),
                     "Failed among acc.": g.failed_among_accepted.mean()})
    return pd.DataFrame(rows)


def table3(e3: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for alpha in SWEEP_ALPHAS:
        g = e3[e3.alpha == alpha]
        c = g[g.certified]
        noise = (expected_violation(int(c.n_cal_class0.median()), int(c.n_test_class0.median()), alpha, DELTA,
                                    "umbrella") if len(c) else math.nan)
        rows.append({"alpha": alpha, "n_min": int(g.n_min.iloc[0]), "Mean n class-0 calibration": g.n_cal_class0.mean(),
                     "Certifiable (share)": g.certified.mean(),
                     "Violation": (c.type1 > alpha).mean() if len(c) else math.nan, "Noise only": noise,
                     "Type I": mean_or_nan(c.type1), "Type II": mean_or_nan(c.type2)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- LaTeX / markdown
def fmt(v, decimals: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{decimals}f}"
    return str(v)


def to_latex(rows: list[list[str]], header: list[str], caption: str, label: str, align: str) -> str:
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def to_markdown(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def write_table(df: pd.DataFrame, name: str, latex_header: list[str], md_header: list[str], caption: str,
                label: str, align: str, files: list[Path]) -> str:
    df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    rows = [[fmt(v) for v in r] for r in df.itertuples(index=False, name=None)]
    (OUT_DIR / f"{name}.tex").write_text(to_latex(rows, latex_header, caption, label, align))
    files += [OUT_DIR / f"{name}.csv", OUT_DIR / f"{name}.tex"]
    return to_markdown(rows, md_header)


# --------------------------------------------------------------------------- figures
def save(fig, name: str, files: list[Path], rect=(0, 0, 1, 1)) -> None:
    fig.tight_layout(rect=rect)
    for ext in ("png", "pdf"):
        p = OUT_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=DPI)
        files.append(p)
    plt.close(fig)


def fig1a(e1: pd.DataFrame, files) -> None:
    fig, axes = plt.subplots(1, len(SHIFT_SITES), figsize=(13, 4.8), sharey=True)
    for ax, site in zip(axes, SHIFT_SITES):
        g = e1[(e1.site == site) & e1.t.notna()]
        orig, adap = g.type1.to_numpy(), g[g.adapted_exists].type1_adapted.to_numpy()
        data, labels, colors = [orig], [f"original t\n(n={len(orig)})\nviol. {np.mean(orig > ALPHA):.3f}"], [COLORS["original"]]
        if len(adap):
            data.append(adap)
            labels.append(f"adapted t\n(n={len(adap)})\nviol. {np.mean(adap > ALPHA):.3f}")
            colors.append(COLORS["adapted"])
        boxes(ax, data, labels, colors)
        if not len(adap):
            ax.set_xlim(0.4, 2.6)
            ax.set_xticks([1, 2], [labels[0], "adapted t\n(n=0)\nnot certifiable"])
        ax.axhline(ALPHA, color="k", ls="--", lw=1.2, label=f"α = {ALPHA}")
        ax.set(title=f"{site}", ylim=(0, 1))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Type I on site (share of failed masks accepted)")
    fig.suptitle(f"Type I over {N_SPLITS} splits on the new sites: original t vs adapted t (α' = α − Δ)\n"
                 f"Dice rule, α = {ALPHA}, δ = {DELTA}; viol. = share of splits with Type I > α; "
                 f"n = splits with a threshold")
    save(fig, "fig1a_type1_original_vs_adapted", files)


def fig1b(df: pd.DataFrame, files) -> None:
    from scorer import fit, score
    from splits import split_column, split_ispy2

    d = df.dropna(subset=[RULE]).reset_index(drop=True)
    split = split_column(d, split_ispy2(d, RULE, 0)).to_numpy()
    s = score(fit(d[split == "train"], RULE), d)
    y = d[RULE].astype(int).to_numpy()
    p = np.sort(s[(split == "test") & (y == 1)])
    fig, axes = plt.subplots(1, len(SHIFT_SITES), figsize=(14, 4.6), sharey=True)
    for ax, site in zip(axes, SHIFT_SITES):
        q = np.sort(s[(d.collection.to_numpy() == site) & (y == 1)])
        x = np.concatenate([p, q])
        fp, fq = np.searchsorted(p, x, "right") / len(p), np.searchsorted(q, x, "right") / len(q)
        i = int(np.argmax(np.abs(fp - fq)))
        D = float(ks_2samp(p, q).statistic)
        ax.step(p, np.arange(1, len(p) + 1) / len(p), where="post", color="#7f7f7f", lw=2,
                label=f"ISPY2 test (n={len(p)})")
        ax.step(q, np.arange(1, len(q) + 1) / len(q), where="post", color=SITE_COLORS[site], lw=2,
                label=f"{site} (n={len(q)})")
        ax.vlines(x[i], min(fp[i], fq[i]), max(fp[i], fq[i]), colors="k", lw=2.5)
        ax.annotate(f"Δ = {D:.3f}", (x[i], (fp[i] + fq[i]) / 2), xytext=(8, 0), textcoords="offset points",
                    fontsize=10, va="center")
        ax.set(title=site, xlabel="score S = P(good mask)", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("empirical CDF of class-0 (failed-mask) scores")
    fig.suptitle("Class-0 score distributions, ISPY2 test vs each new site (split seed 0, Dice rule); "
                 "black bar = KS distance Δ")
    save(fig, "fig1b_ecdf_ks_seed0", files)


def fig2(e2: pd.DataFrame, files) -> None:
    methods = ("umbrella", "naive", "fixed", "random")
    data = [e2[(e2.method == m) & e2.certified].type1.to_numpy() for m in methods]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    boxes(ax, data, [f"{m}\nviol. {np.mean(d > ALPHA):.3f}" for m, d in zip(methods, data)],
          [COLORS[m] for m in methods])
    ax.axhline(ALPHA, color="k", ls="--", lw=1.2, label=f"α = {ALPHA}")
    ax.set(ylabel="Type I on ISPY2 test (share of failed masks accepted)",
           title=f"Type I over {N_SPLITS} splits, ISPY2 test, Dice rule, with the random-score baseline\n"
                 f"(α = {ALPHA}, δ = {DELTA}; viol. = share of splits with Type I > α)")
    ax.legend()
    save(fig, "fig2_type1_with_random_baseline", files)


def fig3(e3: pd.DataFrame, files) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    c = e3[e3.certified]
    for col, color, name in (("type1", "#d62728", "Type I"), ("type2", "#1f77b4", "Type II")):
        g = c.groupby("alpha")[col]
        mean, lo, hi = g.mean(), g.quantile(0.05), g.quantile(0.95)
        ax.plot(mean.index, mean.values, "o-", color=color, label=f"mean {name} (certified splits)")
        ax.fill_between(mean.index, lo.values, hi.values, color=color, alpha=0.15, label=f"{name} 5–95% over splits")
    ax.plot([0, 0.22], [0, 0.22], "k--", lw=1, label="Type I = α")
    for alpha in SWEEP_ALPHAS:
        g = e3[e3.alpha == alpha]
        if not g.certified.any():
            ax.annotate(f"α = {alpha}: not certifiable\n(n_min = {int(g.n_min.iloc[0])} > n ≈ {g.n_cal_class0.mean():.0f})",
                        (alpha, 0.5), fontsize=8, ha="left", va="center", xytext=(4, 0), textcoords="offset points")
            ax.axvline(alpha, color="gray", ls=":", lw=1)
    ax.set(xlabel="α (target Type I)", ylabel="error rate on ISPY2 test", xticks=SWEEP_ALPHAS, xlim=(0, 0.22),
           ylim=(0, 1), title=f"Umbrella threshold over α (δ = {DELTA}, Dice rule, {N_SPLITS} splits)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig3_alpha_sweep", files)


# --------------------------------------------------------------------------- checks against the existing audit
def consistency_checks(e1: pd.DataFrame, e2: pd.DataFrame, e3: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not AUDIT_PER_SEED.exists():
        return pd.DataFrame([{"Check": "outputs/audit/per_seed.csv present", "Max |difference|": math.nan,
                              "Result": "SKIPPED"}])
    ps = pd.read_csv(AUDIT_PER_SEED)
    ps = ps[(ps.rule == RULE) & (ps.delta == DELTA)]
    u = ps[(ps.method == "umbrella") & (ps.alpha == ALPHA)]
    m1 = e1.merge(u[u.site.isin(SHIFT_SITES)][["seed", "site", "t", "delta_ks", "type1"]], on=["seed", "site"],
                  suffixes=("", "_audit"))
    for col, ref in (("t", "t_audit"), ("delta", "delta_ks"), ("type1", "type1_audit")):
        diff = float((m1[col] - m1[ref]).abs().max())
        rows.append({"Check": f"Exp 1 {col} vs run_audit per_seed.csv ({len(m1)} split-site rows)",
                     "Max |difference|": diff, "Result": "PASS" if diff < 1e-9 else "FAIL"})
    a = ps[(ps.site == "ISPY2 test") & (ps.alpha == ALPHA)]
    m2 = e2[e2.method != "random"].merge(a[["seed", "method", "type1", "type2"]], on=["seed", "method"],
                                          suffixes=("", "_audit"))
    for col in ("type1", "type2"):
        diff = float((m2[col] - m2[f"{col}_audit"]).abs().max())
        rows.append({"Check": f"Exp 2 umbrella/naive/fixed {col} vs run_audit ({len(m2)} rows)",
                     "Max |difference|": diff, "Result": "PASS" if diff < 1e-9 else "FAIL"})
    b = ps[(ps.site == "ISPY2 test") & (ps.method == "umbrella")]
    m3 = e3.merge(b[["seed", "alpha", "type1", "certified"]], on=["seed", "alpha"], suffixes=("", "_audit"))
    diff = float((m3.type1 - m3.type1_audit).abs().max())
    rows.append({"Check": f"Exp 3 alpha in (0.05, 0.1, 0.2) Type I vs run_audit ({len(m3)} rows)",
                 "Max |difference|": diff, "Result": "PASS" if diff < 1e-9 else "FAIL"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- review package
def write_review(t1, t2, t3, checks, e1, e2, e3, runtime: float, files: list[Path]) -> None:
    from labels import RED, autosize, write_sheet

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    xlsx = REVIEW_DIR / "experiments_extra_review.xlsx"
    summary = pd.DataFrame([
        {"Item": "Setting", "Value": f"Dice rule, alpha = {ALPHA}, delta = {DELTA}, {N_SPLITS} splits (seeds 0..499)"},
        {"Item": "Runtime (s)", "Value": round(runtime, 1)},
        *[{"Item": r.Check, "Value": f"{r.Result} (max |diff| = {r._2:.2e})"} for r in checks.itertuples()],
    ])
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        write_sheet(w, "summary", summary, [(summary.Value.astype(str).str.contains("FAIL"), None, RED)])
        write_sheet(w, "table1_shift", t1.round(4), [
            (t1["Type I <= alpha + Delta (share)"] < 1 - DELTA, ["Type I <= alpha + Delta (share)"], RED),
            (t1["Violation (original t)"] > DELTA, ["Violation (original t)"], RED),
            (t1["Violation (adapted t)"] > DELTA, ["Violation (adapted t)"], RED)],
            title="Experiment 1: domain shift and Proposition 4.1 (red: bound share < 1 - delta, violation > delta)")
        write_sheet(w, "table2_random", t2.round(4), [(t2.Violation > DELTA, ["Violation"], RED)],
                    title="Experiment 2: random-score baseline on ISPY2 test (red: violation > delta)")
        write_sheet(w, "table3_alpha", t3.round(4), [(t3["Certifiable (share)"] < 1, ["Certifiable (share)"], RED),
                                                     (t3.Violation > DELTA, ["Violation"], RED)],
                    title="Experiment 3: alpha sweep (red: not always certifiable, or violation > delta)")
        write_sheet(w, "exp1_per_split", e1.round(5))
        write_sheet(w, "exp2_per_split", e2.round(5))
        write_sheet(w, "exp3_per_split", e3.round(5))
        autosize(w)
    files.append(xlsx)
    readme = REVIEW_DIR / "README.md"
    readme.write_text(f"""# Extra experiments review — experiments_extra.py

Setting: Dice rule, alpha = {ALPHA}, delta = {DELTA}, the same {N_SPLITS} ISPY2 splits as run_audit.py
(splits.split_ispy2, seeds 0..499); scorer refit per split; umbrella threshold t = T(k*).
Proposition 4.1 = paper numbering (Proposition 3.2 in the repo). Tables, figures and summary.md
are in outputs/experiments_extra/.

## experiments_extra_review.xlsx
| Sheet | How it was made | What to check |
|---|---|---|
| summary | Setting, runtime, consistency checks against outputs/audit/per_seed.csv | All PASS (same t, Delta and Type I as the main audit) |
| table1_shift | Exp 1 per site: Delta mean / P5 / P95; original t: Type I, violation, share with Type I <= alpha + Delta; share with an adapted t (alpha' = alpha - Delta > 0 and n >= n_min(alpha')); adapted t: Type I, Type II, violation | Bound share >= 0.95; how often the adapted t exists |
| table2_random | Exp 2: umbrella / naive / fixed / random scores on ISPY2 test: violation, noise only, Type I, Type II, failed among accepted | Random: Type I <= alpha, Type II about 1 - alpha |
| table3_alpha | Exp 3: per alpha: n_min, mean class-0 calibration n, certifiable share; certified splits: violation, Type I, Type II | Where certification fails (n < n_min) |
| exp1/2/3_per_split | One row per split (and site / method / alpha) | Raw data |

## Figures (outputs/experiments_extra/, PNG and PDF)
| File | How it was made | What to check |
|---|---|---|
| fig1a_type1_original_vs_adapted | Type I on each new site over splits, original vs adapted t, dashed alpha | Adapted boxes below alpha where they exist |
| fig1b_ecdf_ks_seed0 | ECDFs of class-0 scores, ISPY2 test vs each site, split seed 0, KS distance marked | Site curve to the right = failed masks score higher |
| fig2_type1_with_random_baseline | Existing Type I box plot plus the random-score baseline | Random below alpha like the umbrella |
| fig3_alpha_sweep | Mean Type I / Type II (5-95% bands) vs alpha, line Type I = alpha | Cost of a smaller alpha; alpha = 0.01 not certifiable |
""")
    files.append(readme)


def write_summary(md: dict[str, str], checks: pd.DataFrame, runtime: float) -> Path:
    def img(name):
        return f"![{name}]({name}.png)"
    text = f"""# Extra experiments (step 7)

Setting: Dice rule (DSC < 0.9 = failed, NP class 0), alpha = {ALPHA}, delta = {DELTA}, the same {N_SPLITS}
ISPY2 splits (seeds 0..499) as the main audit; scorer refit on each split's ISPY2 train; umbrella
threshold t = T(k*) on the split's class-0 calibration scores. Runtime: {runtime:.1f} s.
Consistency with the main audit (outputs/audit/per_seed.csv): {', '.join(sorted(set(checks.Result)))}.

## Experiment 1: domain shift and Proposition 4.1
Delta = KS distance between the split's ISPY2-test class-0 scores and the site's class-0 scores
(uses the site labels: a check of the bound, not a deployable method). Adapted threshold: umbrella
with alpha' = alpha - Delta when alpha' > 0 and n_class0_cal >= n_min(alpha', delta).

{md['t1']}

{img('fig1a_type1_original_vs_adapted')}

{img('fig1b_ecdf_ks_seed0')}

## Experiment 2: random-score baseline
Scores replaced by i.i.d. Uniform(0, 1) (np.random.default_rng(100000 + seed)), umbrella on the same
class-0 calibration samples, evaluated on ISPY2 test. Expected: Type I <= alpha, Type II about 1 - alpha.

{md['t2']}

{img('fig2_type1_with_random_baseline')}

## Experiment 3: sweep over alpha (delta = {DELTA})

{md['t3']}

{img('fig3_alpha_sweep')}
"""
    path = OUT_DIR / "summary.md"
    path.write_text(text)
    return path


# --------------------------------------------------------------------------- main
def main() -> None:
    from scorer import load_data

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    df, info = load_data()
    res = Parallel(n_jobs=args.jobs)(delayed(run_split)(s, df) for s in range(N_SPLITS))
    e1 = pd.DataFrame([r for x in res for r in x["exp1"]])
    e2 = pd.DataFrame([r for x in res for r in x["exp2"]])
    e3 = pd.DataFrame([r for x in res for r in x["exp3"]])
    runtime = time.perf_counter() - start
    for name, e in (("exp1_per_split", e1), ("exp2_per_split", e2), ("exp3_per_split", e3)):
        e.to_csv(OUT_DIR / f"{name}.csv", index=False)
    print(f"Data: {info['rows used']} rows; {N_SPLITS} splits in {runtime:.1f} s")

    checks = consistency_checks(e1, e2, e3)
    print(checks.to_string(index=False))
    t1, t2, t3 = table1(e1), table2(e2), table3(e3)
    files: list[Path] = []
    md = {}
    # Table 1 shows Delta P5-P95 as one range column, so its rows are built here
    t1_disp = t1[["Site", "Delta mean"]].copy()
    t1_disp["Delta range"] = [f"{a:.3f}--{b:.3f}" for a, b in zip(t1["Delta P5"], t1["Delta P95"])]
    for c in ["Type I (original t)", "Violation (original t)", "Type I <= alpha + Delta (share)",
              "Adapted t exists (share)", "Type I (adapted t)", "Type II (adapted t)", "Violation (adapted t)"]:
        t1_disp[c] = t1[c]
    t1.to_csv(OUT_DIR / "table1_shift.csv", index=False)
    rows1 = [[fmt(v) for v in r] for r in t1_disp.itertuples(index=False, name=None)]
    (OUT_DIR / "table1_shift.tex").write_text(to_latex(
        rows1,
        ["Site", "$\\Delta$ mean", "$\\Delta$ 5--95\\%", "Type I", "Violation", "Type I $\\le \\alpha + \\Delta$",
         "Adapted exists", "Type I (adapt.)", "Type II (adapt.)", "Violation (adapt.)"],
        f"Domain shift and Proposition 4.1 on the new sites. {SETTING}. $\\Delta$: KS distance between the "
        f"ISPY2-test and site class-0 scores (uses the site labels). Type I, Violation and the bound share use "
        f"the original threshold; the adapted threshold uses $\\alpha' = \\alpha - \\Delta$ and exists when "
        f"$\\alpha' > 0$ and $n \\ge n_{{\\min}}(\\alpha', \\delta)$.",
        "tab:extra_exp1", "lccccccccc"))
    files += [OUT_DIR / "table1_shift.csv", OUT_DIR / "table1_shift.tex"]
    md["t1"] = to_markdown([[r[0], r[1], r[2].replace("--", "–"), *r[3:]] for r in rows1],
                           ["Site", "Δ mean", "Δ 5–95%", "Type I (orig. t)", "Violation (orig. t)", "Type I ≤ α + Δ",
                            "Adapted t exists", "Type I (adapt. t)", "Type II (adapt. t)", "Violation (adapt. t)"])
    hdr2 = ["Threshold", "Violation", "Noise only", "Type I", "Type II", "Failed among acc."]
    md["t2"] = write_table(
        t2, "table2_random_baseline", hdr2, hdr2,
        f"ISPY2 test with the random-score baseline. {SETTING}. Random: scores i.i.d.\\ Uniform(0, 1), "
        f"independent of $X$ and $Y$, thresholded by Algorithm 1 on the same calibration class-0 samples.",
        "tab:extra_exp2", "lccccc", files)
    t3_disp = t3.copy()
    md["t3"] = write_table(
        t3_disp, "table3_alpha_sweep",
        ["$\\alpha$", "$n_{\\min}$", "Mean $n$ (class 0, cal.)", "Certifiable", "Violation", "Noise only", "Type I",
         "Type II"],
        ["α", "n_min", "Mean n (class 0, cal.)", "Certifiable", "Violation", "Noise only", "Type I", "Type II"],
        f"Umbrella threshold on ISPY2 for several $\\alpha$. Dice rule (DSC $<$ 0.9 = failed), $\\delta = {DELTA}$, "
        f"{N_SPLITS} splits. Violation, Noise only, Type I and Type II are over certified splits "
        f"($n \\ge n_{{\\min}}$); Noise only is the violation rate expected from test-set noise alone.",
        "tab:extra_exp3", "cccccccc", files)
    # Paper version of Table 1: original-threshold columns only, Delta as mean (5-95%)
    rows1p = [[site, f"{m:.3f} ({a:.3f}--{b:.3f})", fmt(t1v), fmt(viol), fmt(bound)]
              for site, m, a, b, t1v, viol, bound in t1[["Site", "Delta mean", "Delta P5", "Delta P95",
                                                         "Type I (original t)", "Violation (original t)",
                                                         "Type I <= alpha + Delta (share)"]].itertuples(index=False)]
    (OUT_DIR / "table1_shift_paper.tex").write_text(to_latex(
        rows1p,
        ["Site", "$\\Delta$ mean (5--95\\%)", "Type I (orig.\\ $t$)", "Violation (orig.\\ $t$)",
         "Type I $\\le \\alpha + \\Delta$"],
        f"Domain shift and Proposition 4.1 on the new sites. {SETTING}. $\\Delta$: KS distance between the "
        f"ISPY2-test and site class-0 scores (uses the site labels). Type I, Violation and the bound share use "
        f"the threshold $t$ calibrated on ISPY2.",
        "tab:extra_exp1", "lcccc"))
    files.append(OUT_DIR / "table1_shift_paper.tex")
    md["t1_paper"] = to_markdown([[r[0], r[1].replace("--", "–"), *r[2:]] for r in rows1p],
                                 ["Site", "Δ mean (5–95%)", "Type I (orig. t)", "Violation (orig. t)", "Type I ≤ α + Δ"])

    fig1a(e1, files)
    fig1b(df, files)
    fig2(e2, files)
    fig3(e3, files)
    write_review(t1, t2, t3, checks, e1, e2, e3, runtime, files)
    summary = write_summary(md, checks, runtime)
    files.append(summary)

    for k in ("t1", "t1_paper", "t2", "t3"):
        print(f"\n{md[k]}")
    print("\nFiles:")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
