"""Stricter check of Proposition 4.1 (Type I on a new site <= alpha + Delta) with sample splitting
and a DKW margin.

    python delta_margin.py [--jobs 12]

Setting: provided nnU-Net masks, logistic scorer, Dice rule (Dice < 0.9), alpha = 0.1, delta = 0.05,
the 500 splits / seeds of the existing audit (experiments_extra.run_split, run_audit.run_seed).

Per split and new site Q (DUKE, ISPY1, NACT):
  1. S and t = T(k*) from the existing functions (scorer.fit / score, splits.split_ispy2,
     umbrella.umbrella_threshold); Type I on all of Q's failed masks must equal
     outputs/experiments_extra/exp1_per_split.csv exactly.
  2. P sample: scores of the failed masks of the split's ISPY2 test set (n_P).
  3. Q's failed masks (sorted by patient_id) are permuted with np.random.default_rng(300_000 + seed),
     one generator per split, sites in the order DUKE, ISPY1, NACT; half A = the first floor(n/2),
     half B = the rest.
  4. Delta_plus on A: max_t F_P(t) - F_A(t) over all scores of both samples
     (run_audit.ecdf_diff_stats, unchanged).
  5. eps = sqrt(ln(1/delta') / (2 n_P)) + sqrt(ln(1/delta') / (2 n_A)), delta' = 0.025 (DKW, one-sided,
     once for P and once for A).
  6. bound = min(alpha + Delta_plus + eps, 1); holds with probability >= 1 - delta - 2 delta' = 0.90.
  7. Type I on B with the unchanged t: share of B's failed masks with S > t.
Outputs: outputs/delta_margin/ (per_split.csv, table_shift_margin.csv/.tex/.md) and review/.
See docs/experiments/10_delta_margin.md.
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

from config import OUTPUT_DIR  # noqa: E402

ALPHA, DELTA = 0.1, 0.05
DELTA_PRIME = 0.025
RULE = "bad_dice"
N_SPLITS = 500
SITES = ("DUKE", "ISPY1", "NACT")           # fixed order for the random halves
HALF_SEED_OFFSET = 300_000
OUT_DIR = OUTPUT_DIR / "delta_margin"
REVIEW_DIR = OUT_DIR / "review"
EXISTING_EXP1 = OUTPUT_DIR / "experiments_extra" / "exp1_per_split.csv"
SITE_COLORS = {"DUKE": "#1f77b4", "ISPY1": "#d62728", "NACT": "#9467bd"}
DPI = 150


# --------------------------------------------------------------------------- the two quantities
def delta_plus(p: np.ndarray, a: np.ndarray) -> float:
    """max_t F_P(t) - F_A(t) (share of scores <= t), at every score of both samples.
    Same as run_audit.ecdf_diff_stats (reused unchanged): the value at the largest score is 0, so it is >= 0."""
    from run_audit import ecdf_diff_stats
    return ecdf_diff_stats(p, a)[1]


def dkw_eps(n_p: int, n_a: int, delta_prime: float = DELTA_PRIME) -> float:
    """One-sided DKW margin for both empirical CDFs: sqrt(ln(1/d') / 2 n_P) + sqrt(ln(1/d') / 2 n_A)."""
    if n_p <= 0 or n_a <= 0:
        return math.nan
    c = math.log(1 / delta_prime) / 2
    return math.sqrt(c / n_p) + math.sqrt(c / n_a)


# --------------------------------------------------------------------------- one split
def run_split(seed: int, df: pd.DataFrame) -> list[dict]:
    from scorer import fit, score
    from splits import split_column, split_ispy2
    from umbrella import umbrella_threshold

    d = df.dropna(subset=[RULE]).reset_index(drop=True)
    split = split_column(d, split_ispy2(d, RULE, seed)).to_numpy()
    s = score(fit(d[split == "train"], RULE), d)
    y = d[RULE].astype(int).to_numpy()
    coll = d["collection"].to_numpy()
    t = umbrella_threshold(s[(split == "calibration") & (y == 1)], ALPHA, DELTA).t
    p = s[(split == "test") & (y == 1)]
    rng = np.random.default_rng(HALF_SEED_OFFSET + seed)
    rows = []
    for site in SITES:
        idx = np.flatnonzero((coll == site) & (y == 1))
        idx = idx[np.argsort(d.patient_id.to_numpy()[idx], kind="stable")]
        q = s[idx]
        perm = rng.permutation(len(idx))
        n_a = len(idx) // 2
        a, b = q[perm[:n_a]], q[perm[n_a:]]
        row = {"seed": seed, "site": site, "t": t, "n_P": len(p), "n_Q": len(q), "n_A": len(a), "n_B": len(b),
               "type1_all_Q": float(np.mean(q > t)) if t is not None else math.nan}
        if t is not None:
            dp, eps = delta_plus(p, a), dkw_eps(len(p), len(a))
            bound = min(ALPHA + dp + eps, 1.0)
            t1b = float(np.mean(b > t))
            row.update(delta_plus=dp, eps=eps, bound=bound, type1_B=t1b, type1_B_above_alpha=bool(t1b > ALPHA),
                       bound_holds_B=bool(t1b <= bound))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- table / outputs
def q(x, p) -> float:
    return float(np.percentile(pd.Series(x, dtype=float).dropna(), p))


def site_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for site in SITES:
        g = ps[(ps.site == site) & ps.t.notna()]
        rows.append({"Site": site, "Splits (n)": len(g), "n_P mean": g.n_P.mean(), "n_A mean": g.n_A.mean(),
                     "n_B mean": g.n_B.mean(), "Delta_plus mean": g.delta_plus.mean(),
                     "Delta_plus P5": q(g.delta_plus, 5), "Delta_plus P95": q(g.delta_plus, 95),
                     "eps mean": g.eps.mean(), "Bound mean": g.bound.mean(), "Bound P5": q(g.bound, 5),
                     "Bound P95": q(g.bound, 95), "Type I on B mean": g.type1_B.mean(),
                     "Violation on B (Type I > alpha)": g.type1_B_above_alpha.mean(),
                     "Type I on B <= bound (share)": g.bound_holds_B.mean(),
                     "Mean slack (bound - Type I on B)": (g.bound - g.type1_B).mean()})
    return pd.DataFrame(rows)


def display_rows(t: pd.DataFrame) -> list[list[str]]:
    from experiments_extra import fmt
    out = []
    for _, r in t.iterrows():
        out.append([r.Site, f"{r['n_P mean']:.1f}", f"{r['n_A mean']:.1f}", f"{r['n_B mean']:.1f}",
                    f"{fmt(r['Delta_plus mean'])} ({fmt(r['Delta_plus P5'])}--{fmt(r['Delta_plus P95'])})",
                    fmt(r["eps mean"]), f"{fmt(r['Bound mean'])} ({fmt(r['Bound P5'])}--{fmt(r['Bound P95'])})",
                    fmt(r["Type I on B mean"]), fmt(r["Violation on B (Type I > alpha)"]),
                    fmt(r["Type I on B <= bound (share)"])])
    return out


def write_latex(t: pd.DataFrame, path: Path) -> None:
    from experiments_extra import to_latex
    header = ["Site", "$n_P$", "$n_A$", "$n_B$", "$\\Delta_+$ mean (5--95\\%)", "$\\varepsilon$",
              "Bound mean (5--95\\%)", "Type I on $B$", "Violation on $B$", "Type I$_B \\le$ bound"]
    caption = (f"Proposition 4.1 with sample splitting and a DKW margin. Provided nnU-Net masks, logistic "
               f"scorer, Dice rule (DSC $<$ 0.9 = failed), $\\alpha = {ALPHA}$, $\\delta = {DELTA}$, "
               f"$\\delta' = {DELTA_PRIME}$, {N_SPLITS} splits. Each site's failed masks are split at random "
               f"into halves $A$ and $B$; $\\Delta_+ = \\max_t \\hat F_P(t) - \\hat F_A(t)$ with $P$ the "
               f"ISPY2-test failed masks; $\\varepsilon = \\sqrt{{\\ln(1/\\delta')/2n_P}} + "
               f"\\sqrt{{\\ln(1/\\delta')/2n_A}}$; bound $= \\min(\\alpha + \\Delta_+ + \\varepsilon, 1)$, valid with "
               f"probability $\\ge 1 - \\delta - 2\\delta' = {1 - DELTA - 2 * DELTA_PRIME:.2f}$. Type I and the "
               f"violation rate ($>\\alpha$) are measured on $B$ with the ISPY2-calibrated threshold; "
               f"$n$ are means over splits.")
    tex = to_latex([[c.replace("--", "--") for c in r] for r in display_rows(t)], header, caption,
                   "tab:shift_margin", "lccccccccc")
    tex = tex.replace("\\begin{tabular}", "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}") \
             .replace("\\end{tabular}", "\\end{tabular}%\n}")
    path.write_text(tex)


def figure(ps: pd.DataFrame, files: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    pos, labels = [], []
    for i, site in enumerate(SITES):
        g = ps[(ps.site == site) & ps.t.notna()]
        for j, (col, name, alpha_) in enumerate((("type1_B", "Type I on B", 0.35), ("bound", "bound", 0.8))):
            bp = ax.boxplot([g[col].to_numpy()], positions=[i * 3 + j], widths=0.7, patch_artist=True,
                            flierprops={"markersize": 2})
            bp["boxes"][0].set_facecolor(SITE_COLORS[site])
            bp["boxes"][0].set_alpha(alpha_)
            pos.append(i * 3 + j)
            labels.append(f"{site}\n{name}\n(n_B≈{g.n_B.mean():.0f})" if j == 0 else
                          f"{site}\n{name}\n(holds {g.bound_holds_B.mean():.1%})")
    ax.axhline(ALPHA, color="k", ls="--", lw=1.2, label=f"α = {ALPHA}")
    ax.set_xticks(pos, labels, fontsize=8)
    ax.set(ylabel="share of failed masks accepted / bound", ylim=(-0.02, 1.05),
           title=f"Type I on half B vs bound α + Δ₊(A) + ε over {N_SPLITS} splits\n"
                 f"(nnU-Net masks, logistic, Dice rule; α = {ALPHA}, δ = {DELTA}, δ' = {DELTA_PRIME})")
    ax.title.set_fontsize(10)
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = REVIEW_DIR / "type1_B_vs_bound.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def write_readme(files: list[Path], check: dict) -> None:
    (REVIEW_DIR / "README.md").write_text(f"""# Proposition 4.1 with sample splitting and a DKW margin — delta_margin.py

Setting: provided nnU-Net masks, logistic scorer, Dice rule, alpha = {ALPHA}, delta = {DELTA},
delta' = {DELTA_PRIME}, the {N_SPLITS} splits of the existing audit. For every split and new site, the
site's failed masks are split at random (np.random.default_rng({HALF_SEED_OFFSET} + seed), sites in the order
{", ".join(SITES)}) into half A (floor(n/2)) and half B (the rest). Delta_plus is estimated on A against the
ISPY2-test failed masks, eps is the DKW margin, and the Type I error of the unchanged umbrella threshold is
measured on B. Commands and decisions: docs/experiments/10_delta_margin.md.

Consistency check: Type I on all of each site's failed masks equals
outputs/experiments_extra/exp1_per_split.csv in {check['rows']} of {check['rows']} rows
(max abs difference {check['max_diff']:.1e}; thresholds max abs difference {check['t_diff']:.1e}).

| File | How it was made | What to check |
|---|---|---|
| delta_margin_review.xlsx / summary | One row per site: n, Delta_plus, eps, bound (means, P5–P95), Type I on B, violation rate, share Type I_B <= bound | Share >= 0.90 on every site (red if not) |
| delta_margin_review.xlsx / consistency | Type I on all of Q vs the existing per-split results | Max difference 0 |
| delta_margin_review.xlsx / settings | Constants used | |
| delta_margin_review.xlsx / per_split | One row per split and site | Spot checks |
| type1_B_vs_bound.png | Distribution over splits of Type I on B (light) and the bound (dark) per site; dashed line at alpha | How far the bound is above the observed Type I |
| ../table_shift_margin.tex / .md / .csv | The table (LaTeX: booktabs, resizebox, label tab:shift_margin) | |
""")
    files.append(REVIEW_DIR / "README.md")


def main() -> None:
    from labels import RED, autosize, write_sheet
    from scorer import load_data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    df, info = load_data()
    res = Parallel(n_jobs=args.jobs)(delayed(run_split)(s, df) for s in range(N_SPLITS))
    ps = pd.DataFrame([r for x in res for r in x])
    ps.to_csv(OUT_DIR / "per_split.csv", index=False)
    print(f"Data: {info['rows used']} rows; {N_SPLITS} splits in {time.perf_counter() - t0:.1f} s")

    old = pd.read_csv(EXISTING_EXP1)[["seed", "site", "t", "type1"]]
    m = ps.merge(old, on=["seed", "site"], suffixes=("", "_old"), validate="one_to_one")
    check = {"rows": len(m), "max_diff": float((m.type1_all_Q - m.type1).abs().max()),
             "t_diff": float((m.t - m.t_old).abs().max())}
    if len(m) != len(ps) or check["max_diff"] != 0 or check["t_diff"] != 0:
        raise SystemExit(f"Type I on all of Q does not match {EXISTING_EXP1}: {check}")
    print(f"Consistency: Type I on all of Q and t equal the existing per-split results in all {len(m)} rows")

    tab = site_table(ps)
    tab.to_csv(OUT_DIR / "table_shift_margin.csv", index=False)
    write_latex(tab, OUT_DIR / "table_shift_margin.tex")
    from experiments_extra import to_markdown
    md = to_markdown([[c.replace("--", "–") for c in r] for r in display_rows(tab)],
                     ["Site", "n_P", "n_A", "n_B", "Δ₊ mean (5–95%)", "ε", "Bound mean (5–95%)", "Type I on B",
                      "Violation on B", "Type I_B ≤ bound"])
    (OUT_DIR / "table_shift_margin.md").write_text(md + "\n")

    files: list[Path] = []
    figure(ps, files)
    settings = pd.DataFrame([{"Setting": k, "Value": v} for k, v in {
        "masks": "provided nnU-Net", "scorer": "logistic (scorer.fit)", "rule": RULE, "alpha": ALPHA, "delta": DELTA,
        "delta_prime": DELTA_PRIME, "confidence 1 - delta - 2 delta'": 1 - DELTA - 2 * DELTA_PRIME,
        "splits": f"seeds 0..{N_SPLITS - 1} (splits.split_ispy2)", "half split": f"default_rng({HALF_SEED_OFFSET} + seed), "
        f"sites in order {', '.join(SITES)}, patient_id order before permuting, A = floor(n/2)",
        "cases": f"{info['rows used']} (existing audit list)"}.items()])
    xlsx = REVIEW_DIR / "delta_margin_review.xlsx"
    cons = pd.DataFrame([{"Check": "Type I on all of Q's failed masks vs exp1_per_split.csv", "Rows": check["rows"],
                          "Max abs difference": check["max_diff"]},
                         {"Check": "Threshold t vs exp1_per_split.csv", "Rows": check["rows"],
                          "Max abs difference": check["t_diff"]}])
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        write_sheet(w, "summary", tab.round(4), [(tab["Type I on B <= bound (share)"] < 0.9,
                                                  ["Type I on B <= bound (share)"], RED)],
                    title=f"Per site over {N_SPLITS} splits; red = bound holds in fewer than 90% of splits")
        write_sheet(w, "consistency", cons)
        write_sheet(w, "settings", settings)
        write_sheet(w, "per_split", ps.round(6), [(ps.bound_holds_B == False, ["bound_holds_B"], RED)],  # noqa: E712
                    title="Per split and site (Type I on B > bound in red)")
        autosize(w)
    files.insert(0, xlsx)
    files += [OUT_DIR / "table_shift_margin.tex", OUT_DIR / "table_shift_margin.md", OUT_DIR / "table_shift_margin.csv"]
    write_readme(files, check)
    print("\n" + md)
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
