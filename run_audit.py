"""Repeated-split audit of the umbrella threshold (step 5).

    python run_audit.py [--seeds 500] [--jobs 16] [--fresh] [--review-only]

For each seed and label rule: split ISPY2 (splits.py), fit the scorer on ISPY2 train
(scorer.py), compute thresholds from the ISPY2 calibration bad masks (umbrella.py: umbrella,
naive, fixed), and measure Type 1, Type 2 and bad among accepted on ISPY2 test, DUKE, ISPY1
and NACT.

Proposition 3.2 check (umbrella, shift sites): Delta = KS distance between ISPY2 TEST
bad-mask scores and the site's bad-mask scores (test, not calibration, so Delta is
independent of t); alpha_q = min(alpha + Delta, 1); bound holds if site Type 1 <= alpha_q.
Also: KS on all scores (no labels), and the oracle threshold = the smallest (most permissive)
t with site Type 1 <= alpha, with Type 2 at that t.

Resumable: one CSV per seed in outputs/audit/seeds/; finished seeds are skipped.
Output: outputs/audit/per_seed.csv and outputs/audit/review/.
Caveat: each seed's test Type 1 comes from about 84-104 bad masks, so violation rates include
test-set noise on top of the calibration randomness that delta controls.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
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
from umbrella import (  # noqa: E402
    ALPHAS, DELTAS, FIXED_T, METHOD_COLORS, METHODS, REF_ALPHA, REF_DELTA, error_rates, fixed_threshold,
    naive_threshold, umbrella_threshold, wilson,
)

RULES = ("bad_dice", "bad_rad", "bad_hd95")
RULE_LABELS = {"bad_dice": "Dice (main)", "bad_rad": "Radiologist (clinical)", "bad_hd95": "HD95 (sensitivity)"}
RULE_COLORS = {"bad_dice": "#1f77b4", "bad_rad": "#2ca02c", "bad_hd95": "#ff7f0e"}
SHIFT_SITES = ("DUKE", "ISPY1", "NACT")
SITES = ("ISPY2 test", *SHIFT_SITES)
SITE_COLORS = {"ISPY2 test": "#7f7f7f", "DUKE": "#1f77b4", "ISPY1": "#d62728", "NACT": "#9467bd"}
OUT_DIR = OUTPUT_DIR / "audit"
SEED_DIR = OUT_DIR / "seeds"
REVIEW_DIR = OUT_DIR / "review"
DPI = 150


# --------------------------------------------------------------------------- per seed
def oracle_threshold(bad_scores: np.ndarray, alpha: float) -> float:
    """Smallest t (most permissive) with share of bad scores > t <= alpha."""
    b = np.sort(np.asarray(bad_scores, dtype=float))
    m = len(b)
    if m == 0:
        return math.nan
    j = math.floor(alpha * m + 1e-12)          # bad masks allowed through
    return -math.inf if j >= m else float(b[m - j - 1])


def ecdf_diff_stats(p: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """(two-sided KS, one-sided Delta_plus) between samples p (ISPY2 test) and q (site).

    Delta_plus = max(0, sup_t F_P(t) - F_Q(t)): positive when q scores HIGHER than p, i.e. more
    of the site's bad masks pass a threshold. Evaluated on the pooled sample, where the sup is reached.
    """
    p, q = np.sort(np.asarray(p, float)), np.sort(np.asarray(q, float))
    if len(p) == 0 or len(q) == 0:
        return math.nan, math.nan
    x = np.concatenate([p, q])
    d = np.searchsorted(p, x, side="right") / len(p) - np.searchsorted(q, x, side="right") / len(q)
    return float(np.abs(d).max()), float(max(0.0, d.max()))


def run_seed(seed: int, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long table of results for one seed, plus the ISPY2-test decisions at the reference
    setting (umbrella, alpha = REF_ALPHA, delta = REF_DELTA) for subgroups.py."""
    from scorer import fit, score
    from splits import split_column, split_ispy2

    rows, decisions = [], []
    for rule in RULES:
        d = df.dropna(subset=[rule]).reset_index(drop=True)
        split = split_column(d, split_ispy2(d, rule, seed)).to_numpy()
        model = fit(d[split == "train"], rule)
        s = score(model, d)
        y = d[rule].astype(int).to_numpy()
        coll = d["collection"].to_numpy()
        masks = {"ISPY2 test": split == "test", **{site: coll == site for site in SHIFT_SITES}}
        cal_bad = s[(split == "calibration") & (y == 1)]
        test_bad, test_all = s[masks["ISPY2 test"] & (y == 1)], s[masks["ISPY2 test"]]

        site_stats = {}
        for site in SHIFT_SITES:
            m = masks[site]
            site_stats[site] = {"delta_ks": float(ks_2samp(test_bad, s[m & (y == 1)]).statistic),
                                "delta_plus": ecdf_diff_stats(test_bad, s[m & (y == 1)])[1],
                                "ks_all": float(ks_2samp(test_all, s[m]).statistic)}
        t_ref = umbrella_threshold(cal_bad, REF_ALPHA, REF_DELTA).t
        tm = masks["ISPY2 test"]
        decisions.append(pd.DataFrame({
            "seed": seed, "rule": rule, "patient_id": d.loc[tm, "patient_id"].to_numpy(), "S": s[tm],
            "bad": y[tm], "t": t_ref, "accept": (s[tm] > t_ref).astype(int) if t_ref is not None else -1}))
        for alpha in ALPHAS:
            oracle = {}
            for site in SHIFT_SITES:
                m = masks[site]
                t_or = oracle_threshold(s[m & (y == 1)], alpha)
                e = error_rates(s[m], y[m], t_or)
                oracle[site] = {"oracle_t": t_or, "oracle_type1": e["type1"], "oracle_type2": e["type2"]}
            for delta in DELTAS:
                ths = {"umbrella": umbrella_threshold(cal_bad, alpha, delta),
                       "naive": naive_threshold(cal_bad, alpha), "fixed": fixed_threshold(cal_bad)}
                for method, th in ths.items():
                    for site, m in masks.items():
                        e = error_rates(s[m], y[m], th.t)
                        row = {"seed": seed, "rule": rule, "alpha": alpha, "delta": delta, "method": method,
                               "site": site, "t": th.t, "certified": th.t is not None, "k": th.k,
                               "n_cal_bad": len(cal_bad), **e}
                        if method == "umbrella" and site in SHIFT_SITES:
                            st = site_stats[site]
                            aq = min(alpha + st["delta_ks"], 1.0)
                            aqp = min(alpha + st["delta_plus"], 1.0)
                            row.update(st, alpha_q=aq, alpha_q_plus=aqp, **oracle[site])
                            if th.t is not None:
                                row.update(bound_holds=bool(e["type1"] <= aq), slack=aq - e["type1"],
                                           bound_holds_plus=bool(e["type1"] <= aqp), slack_plus=aqp - e["type1"])
                        rows.append(row)
    return pd.DataFrame(rows), pd.concat(decisions, ignore_index=True)


DECISION_DIR = OUT_DIR / "decisions"
REQUIRED_SEED_COLUMNS = {"delta_plus", "alpha_q_plus", "bound_holds_plus", "slack_plus"}


def _run_and_save(seed: int, df: pd.DataFrame) -> int:
    rows, decisions = run_seed(seed, df)
    rows.to_csv(SEED_DIR / f"seed_{seed:03d}.csv", index=False)
    decisions.to_csv(DECISION_DIR / f"seed_{seed:03d}.csv", index=False)
    return seed


def _seed_is_current(seed: int) -> bool:
    """A cached seed counts as done only if it has every current column and its decisions file."""
    f = SEED_DIR / f"seed_{seed:03d}.csv"
    if not f.exists() or not (DECISION_DIR / f"seed_{seed:03d}.csv").exists():
        return False
    header = set(pd.read_csv(f, nrows=0).columns)
    return REQUIRED_SEED_COLUMNS <= header


# --------------------------------------------------------------------------- noise baseline for Delta
NOISE_SIMS = 5_000
_noise_cache: dict[tuple[int, int], dict] = {}


def delta_noise(n_p: int, n_q: int, n_sims: int = NOISE_SIMS, seed: int = 0) -> dict:
    """Mean and 95th percentile of two-sided KS and Delta_plus under no shift (both samples from
    one continuous distribution); depends only on the sample sizes."""
    key = (n_p, n_q)
    if key not in _noise_cache:
        rng = np.random.default_rng(seed)
        two, plus = np.empty(n_sims), np.empty(n_sims)
        for i in range(n_sims):
            two[i], plus[i] = ecdf_diff_stats(rng.random(n_p), rng.random(n_q))
        _noise_cache[key] = {"delta_noise_mean": two.mean(), "delta_noise_p95": np.percentile(two, 95),
                             "delta_plus_noise_mean": plus.mean(), "delta_plus_noise_p95": np.percentile(plus, 95)}
    return _noise_cache[key]


def add_noise_columns(ps: pd.DataFrame) -> pd.DataFrame:
    """Per umbrella shift-site row: noise baseline for its sample sizes, shift_detected, excess."""
    n_p = (ps[(ps.site == "ISPY2 test") & (ps.method == "umbrella")]
           .groupby(["seed", "rule"]).n_bad.first().rename("n_p_bad"))
    ps = ps.drop(columns=[c for c in ps.columns if c == "n_p_bad"]).merge(n_p, on=["seed", "rule"], how="left")
    has = ps.delta_ks.notna()
    noise = pd.DataFrame([delta_noise(int(a), int(b)) for a, b in zip(ps.loc[has, "n_p_bad"], ps.loc[has, "n_bad"])],
                         index=ps.index[has])
    for c in noise.columns:
        ps[c] = noise[c]
    ps["shift_detected"] = (ps.delta_ks > ps.delta_noise_p95).where(has)
    ps["shift_detected_plus"] = (ps.delta_plus > ps.delta_plus_noise_p95).where(has)
    ps["delta_excess"] = ps.delta_ks - ps.delta_noise_mean
    ps["delta_plus_excess"] = ps.delta_plus - ps.delta_plus_noise_mean
    return ps


def run_all(n_seeds: int, jobs: int, fresh: bool) -> pd.DataFrame:
    from scorer import load_data

    config = {"rules": RULES, "alphas": ALPHAS, "deltas": DELTAS, "methods": METHODS, "fixed_t": FIXED_T,
              "sites": SITES, "splits": "splits.split_ispy2 60/20/20"}
    cfg_path = OUT_DIR / "config.json"
    if fresh:
        for d in (SEED_DIR, DECISION_DIR):
            if d.exists():
                shutil.rmtree(d)
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    DECISION_DIR.mkdir(parents=True, exist_ok=True)
    if cfg_path.exists() and any(SEED_DIR.iterdir()):
        old = json.loads(cfg_path.read_text())
        if old != json.loads(json.dumps(config)):
            raise SystemExit(f"{cfg_path} differs from the current settings; rerun with --fresh")
    cfg_path.write_text(json.dumps(config, indent=2))

    df, info = load_data()
    todo = [s for s in range(n_seeds) if not _seed_is_current(s)]
    print(f"Data: {info['rows used']} rows. Seeds: {n_seeds} requested, {n_seeds - len(todo)} cached and current, "
          f"{len(todo)} to (re)compute with {jobs} jobs")
    if todo:
        Parallel(n_jobs=jobs, verbose=0)(delayed(_run_and_save)(s, df) for s in todo)
    per_seed = pd.concat([pd.read_csv(SEED_DIR / f"seed_{s:03d}.csv") for s in range(n_seeds)], ignore_index=True)
    per_seed = add_noise_columns(per_seed)
    per_seed.to_csv(OUT_DIR / "per_seed.csv", index=False)
    pd.concat([pd.read_csv(DECISION_DIR / f"seed_{s:03d}.csv") for s in range(n_seeds)],
              ignore_index=True).to_csv(OUT_DIR / "test_decisions.csv", index=False)
    return per_seed


# --------------------------------------------------------------------------- noise benchmark
def expected_violation(n_cal: int, m_test: int, alpha: float, delta: float, method: str,
                       n_sims: int = 20_000, seed: int = 0) -> float:
    """Violation rate (empirical test Type 1 > alpha) expected if calibration and test bad-mask
    scores are exchangeable, i.e. when the guarantee holds and only test-set noise remains.
    Distribution-free (ranks only), so uniform scores suffice."""
    from umbrella import naive_k, umbrella_k

    k = umbrella_k(n_cal, alpha, delta) if method == "umbrella" else naive_k(n_cal, alpha)
    if k is None:
        return math.nan
    rng = np.random.default_rng(seed)
    t = np.sort(rng.random((n_sims, n_cal)), axis=1)[:, k - 1]
    # number of m test scores above t ~ Binomial(m, 1 - t)
    type1 = rng.binomial(m_test, 1 - t) / m_test
    return float(np.mean(type1 > alpha))


# --------------------------------------------------------------------------- tables
def p90(x):
    return float(np.nanpercentile(x, 90)) if len(x) else math.nan


def in_site_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    t = ps[ps.site == "ISPY2 test"]
    for (rule, alpha, delta, method), g in t.groupby(["rule", "alpha", "delta", "method"], sort=False):
        c = g[g.certified]
        viol = int((c.type1 > alpha).sum())
        lo, hi = wilson(viol, len(c))
        n_cal, m_test = int(g.n_cal_bad.median()), int(g.n_bad.median())
        expected = expected_violation(n_cal, m_test, alpha, delta, method) if method != "fixed" else math.nan
        rows.append({"Rule": rule, "alpha": alpha, "delta": delta, "Method": method, "Seeds (n)": len(g),
                     "Cannot certify (share)": 1 - len(c) / len(g),
                     "Violation rate (share of seeds with Type 1 > alpha)": viol / len(c) if len(c) else math.nan,
                     "Violation CI low": lo, "Violation CI high": hi,
                     "Expected violation rate from test noise alone (exchangeable)": expected,
                     "Mean Type 1": c.type1.mean(), "P90 Type 1": p90(c.type1), "Mean Type 2": c.type2.mean(),
                     "Mean bad among accepted": c.bad_among_accepted.mean(),
                     "Mean calibration bad (n)": g.n_cal_bad.mean(), "Mean test bad (n)": g.n_bad.mean()})
    return pd.DataFrame(rows)


def shift_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    u = ps[(ps.method == "umbrella") & ps.site.isin(SHIFT_SITES)]
    for (rule, alpha, delta, site), g in u.groupby(["rule", "alpha", "delta", "site"], sort=False):
        c = g[g.certified]
        rows.append({"Rule": rule, "alpha": alpha, "delta": delta, "Site": site, "Certified seeds (n)": len(c),
                     "Bad masks (n)": int(g.n_bad.iloc[0]), "Mean Type 1": c.type1.mean(),
                     "Share of seeds with Type 1 > alpha": (c.type1 > alpha).mean(),
                     "Mean Delta (KS, bad scores)": g.delta_ks.mean(), "Mean KS, all scores": g.ks_all.mean(),
                     "Mean alpha_q = alpha + Delta": g.alpha_q.mean(),
                     "Share of seeds where bound holds": c.bound_holds.astype(float).mean(),
                     "Mean slack (alpha_q - Type 1)": c.slack.mean(), "Mean umbrella t": c.t.mean(),
                     "Mean oracle t": g.oracle_t.replace(-np.inf, np.nan).mean(),
                     "Mean Type 2 (umbrella)": c.type2.mean(), "Mean Type 2 at oracle t": g.oracle_type2.mean(),
                     "Mean bad among accepted": c.bad_among_accepted.mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def ref(ps: pd.DataFrame) -> pd.DataFrame:
    return ps[(ps.alpha == REF_ALPHA) & (ps.delta == REF_DELTA)]


def savefig(fig, name: str, files: list[Path], rect=(0, 0, 1, 1)) -> None:
    path = REVIEW_DIR / name
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def boxes(ax, data: list[np.ndarray], labels: list[str], colors: list[str]) -> None:
    bp = ax.boxplot(data, patch_artist=True, showfliers=True, flierprops={"markersize": 2}, widths=0.6)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(labels) + 1), labels)


def fig_type1_spread(ps, rule, n_seeds, files):
    r = ref(ps)
    r = r[(r.rule == rule) & (r.site == "ISPY2 test") & r.certified]
    data = [r[r.method == m].type1.to_numpy() for m in METHODS]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    boxes(ax, data, [f"{m}\nviol. {np.mean(d > REF_ALPHA):.3f}" for m, d in zip(METHODS, data)],
          [METHOD_COLORS[m] for m in METHODS])
    ax.axhline(REF_ALPHA, color="k", ls="--", lw=1.2, label=f"α = {REF_ALPHA}")
    ax.set(ylabel="Type 1 on ISPY2 test (share of bad masks accepted)",
           title=f"Type 1 over {n_seeds} splits, ISPY2 test, {RULE_LABELS[rule]}\n(α = {REF_ALPHA}, δ = {REF_DELTA}; "
                 f"viol. = share of splits with Type 1 > α)")
    ax.legend()
    savefig(fig, f"type1_spread_ispy2_{rule}.png", files)


def fig_violation_rate(ins, n_seeds, files):
    fig, axes = plt.subplots(1, len(ALPHAS), figsize=(14, 4.8), sharey=True)
    x = np.arange(len(RULES))
    w = 0.26
    for ax, alpha in zip(axes, ALPHAS):
        sub = ins[(ins.alpha == alpha) & (ins.delta == REF_DELTA)]
        for i, m in enumerate(METHODS):
            s = sub[sub.Method == m].set_index("Rule").reindex(RULES)
            v = s["Violation rate (share of seeds with Type 1 > alpha)"]
            ax.bar(x + (i - 1) * w, v, w, color=METHOD_COLORS[m], label=m,
                   yerr=[v - s["Violation CI low"], s["Violation CI high"] - v], capsize=3)
            ax.scatter(x + (i - 1) * w, s["Expected violation rate from test noise alone (exchangeable)"],
                       marker="_", s=250, color="k", zorder=4, label="expected from test noise" if i == 0 else None)
        ax.axhline(REF_DELTA, color="k", ls="--", lw=1.2, label=f"δ = {REF_DELTA}")
        ax.set_xticks(x, [RULE_LABELS[r] for r in RULES], fontsize=8)
        ax.set(title=f"α = {alpha}", ylim=(0, 1.05))
    axes[0].set_ylabel(f"violation rate on ISPY2 test\n(share of {n_seeds} splits with Type 1 > α)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"In-site violation rate with 95% CIs (δ = {REF_DELTA}; black tick = rate expected from test-set noise alone)")
    savefig(fig, "violation_rate.png", files, rect=(0, 0.06, 1, 1))


def fig_tradeoff(ps, files):
    u = ps[(ps.method == "umbrella") & (ps.site == "ISPY2 test") & (ps.delta == REF_DELTA) & ps.certified]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for rule in RULES:
        g = u[u.rule == rule].groupby("alpha").type2
        mean, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
        ax.plot(mean.index, mean.values, "o-", color=RULE_COLORS[rule], label=RULE_LABELS[rule])
        ax.fill_between(mean.index, lo.values, hi.values, color=RULE_COLORS[rule], alpha=0.15)
    ax.set(xlabel="α (target Type 1)", ylabel="Type 2 on ISPY2 test (share of good masks rejected)", xticks=ALPHAS,
           ylim=(0, 1), title=f"Cost of safety: umbrella Type 2 (mean, band = 10th-90th percentile over splits; "
                              f"δ = {REF_DELTA})")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=8)
    savefig(fig, "tradeoff.png", files)


def fig_shift_type1(ps, rule, n_seeds, files):
    r = ref(ps)
    r = r[(r.rule == rule) & (r.method == "umbrella") & r.certified]
    data = [r[r.site == s].type1.to_numpy() for s in SITES]
    nb = [int(r[r.site == s].n_bad.mean()) for s in SITES]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    boxes(ax, data, [f"{s}\n(bad n≈{n})\nviol. {np.mean(d > REF_ALPHA):.2f}" for s, n, d in zip(SITES, nb, data)],
          [SITE_COLORS[s] for s in SITES])
    ax.axhline(REF_ALPHA, color="k", ls="--", lw=1.2, label=f"α = {REF_ALPHA}")
    ax.set(ylabel="Type 1 (share of bad masks accepted)",
           title=f"Umbrella Type 1 by site over {n_seeds} splits, {RULE_LABELS[rule]} (α = {REF_ALPHA}, δ = {REF_DELTA})")
    ax.title.set_fontsize(10)
    ax.legend()
    savefig(fig, f"shift_type1_{rule}.png", files)


def fig_prop32(ps, rule, files, plus: bool = False):
    aq_col, holds_col = ("alpha_q_plus", "bound_holds_plus") if plus else ("alpha_q", "bound_holds")
    r = ref(ps)
    r = r[(r.rule == rule) & (r.method == "umbrella") & r.site.isin(SHIFT_SITES) & r.certified]
    fig, axes = plt.subplots(1, len(SHIFT_SITES), figsize=(14, 4.6), sharex=True, sharey=True)
    lim = max(r[aq_col].max(), r.type1.max()) * 1.05
    for ax, site in zip(axes, SHIFT_SITES):
        g = r[r.site == site]
        ax.scatter(g[aq_col], g.type1, s=8, alpha=0.4, color=SITE_COLORS[site])
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="y = x")
        ax.axhline(REF_ALPHA, color="gray", ls=":", lw=1, label=f"α = {REF_ALPHA}")
        xl = ("α_q+ = α + Δ+ (Δ+ = one-sided, site bad scores higher)" if plus
              else "α_q = α + Δ (Δ = KS, ISPY2-test vs site bad scores)")
        ax.set(title=f"{site}: bound holds in {g[holds_col].astype(float).mean():.1%} of {len(g)} splits",
               xlabel=xl, xlim=(0, lim), ylim=(0, lim))
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("site Type 1 (umbrella t)")
    fig.suptitle(f"Proposition 3.2 check{' with one-sided Δ+' if plus else ''}, {RULE_LABELS[rule]} "
                 f"(α = {REF_ALPHA}, δ = {REF_DELTA}); points below y = x: bound holds")
    savefig(fig, f"prop32_check{'_plus' if plus else ''}_{rule}.png", files)


def delta_table(ps: pd.DataFrame) -> pd.DataFrame:
    """Per rule x site (umbrella, reference alpha/delta): Delta and Delta_plus vs noise, bounds."""
    r = ref(ps)
    r = r[(r.method == "umbrella") & r.site.isin(SHIFT_SITES)]
    rows = []
    for (rule, site), g in r.groupby(["rule", "site"], sort=False):
        c = g[g.certified]
        rows.append({
            "Rule": rule, "Site": site, "ISPY2 test bad (n)": int(g.n_p_bad.median()), "Site bad (n)": int(g.n_bad.median()),
            "Mean Delta (two-sided KS)": g.delta_ks.mean(), "Noise mean Delta": g.delta_noise_mean.iloc[0],
            "Noise P95 Delta": g.delta_noise_p95.iloc[0], "Shift detected, Delta (share of seeds)": g.shift_detected.astype(float).mean(),
            "Mean Delta_plus (one-sided)": g.delta_plus.mean(), "Noise mean Delta_plus": g.delta_plus_noise_mean.iloc[0],
            "Noise P95 Delta_plus": g.delta_plus_noise_p95.iloc[0],
            "Shift detected, Delta_plus (share of seeds)": g.shift_detected_plus.astype(float).mean(),
            "Mean excess Delta - noise mean": g.delta_excess.mean(), "Mean excess Delta_plus - noise mean": g.delta_plus_excess.mean(),
            "Mean Type 1": c.type1.mean(), "Bound holds, Delta (share)": c.bound_holds.astype(float).mean(),
            "Bound holds, Delta_plus (share)": c.bound_holds_plus.astype(float).mean(),
            "Mean slack, Delta": c.slack.mean(), "Mean slack, Delta_plus": c.slack_plus.mean()})
    return pd.DataFrame(rows)


def fig_delta_vs_noise(ps, files):
    r = ref(ps)
    r = r[(r.method == "umbrella") & r.site.isin(SHIFT_SITES)]
    fig, axes = plt.subplots(1, len(RULES), figsize=(15, 5), sharey=True)
    w = 0.36
    for ax, rule in zip(axes, RULES):
        g = r[r.rule == rule]
        for i, (col, mcol, pcol, name, color) in enumerate((
                ("delta_ks", "delta_noise_mean", "delta_noise_p95", "Δ (two-sided)", "#7f7f7f"),
                ("delta_plus", "delta_plus_noise_mean", "delta_plus_noise_p95", "Δ+ (one-sided)", "#d62728"))):
            pos = np.arange(len(SHIFT_SITES)) + (i - 0.5) * w
            data = [g[g.site == s][col].to_numpy() for s in SHIFT_SITES]
            bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, flierprops={"markersize": 2})
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.5)
            for p, s in zip(pos, SHIFT_SITES):
                h = g[g.site == s]
                ax.hlines(h[mcol].iloc[0], p - w / 2, p + w / 2, colors="k", lw=1.5)
                ax.hlines(h[pcol].iloc[0], p - w / 2, p + w / 2, colors="k", lw=1.2, linestyles="--")
            ax.plot([], [], "s", color=color, alpha=0.5, label=name)
        ax.plot([], [], "k-", label="noise mean (no shift)")
        ax.plot([], [], "k--", label="noise 95th percentile")
        ax.set_xticks(np.arange(len(SHIFT_SITES)),
                      [f"{s}\n(bad n={int(g[g.site == s].n_bad.median())})" for s in SHIFT_SITES])
        ax.set(title=f"{RULE_LABELS[rule]} (ISPY2 test bad n={int(g.n_p_bad.median())})", ylim=(0, 0.8))
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("shift statistic between ISPY2-test and site bad-mask scores")
    fig.suptitle(f"Δ and Δ+ over {r.seed.nunique()} splits vs their no-shift noise level ({NOISE_SIMS:,} simulations)")
    savefig(fig, "delta_vs_noise.png", files)


def fig_delta_vs_ks(ps, files):
    r = ref(ps)
    r = r[(r.method == "umbrella") & r.site.isin(SHIFT_SITES)]
    fig, axes = plt.subplots(1, len(RULES), figsize=(14, 4.6), sharex=True, sharey=True)
    for ax, rule in zip(axes, RULES):
        g = r[r.rule == rule]
        for site in SHIFT_SITES:
            h = g[g.site == site]
            ax.scatter(h.ks_all, h.delta_ks, s=8, alpha=0.4, color=SITE_COLORS[site],
                       label=f"{site} (r = {h.ks_all.corr(h.delta_ks):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(title=RULE_LABELS[rule], xlabel="KS on all scores (no labels needed)", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Δ = KS on bad-mask scores (needs labels)")
    fig.suptitle(f"Labelled shift Δ vs label-free KS, ISPY2 test vs each site ({r.seed.nunique()} splits)")
    savefig(fig, "delta_vs_unlabelled_ks.png", files)


def fig_bad_among_accepted(ps, n_seeds, files):
    r = ref(ps)
    r = r[(r.method == "umbrella") & r.certified]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.26
    for i, rule in enumerate(RULES):
        data = [r[(r.rule == rule) & (r.site == s)].bad_among_accepted.dropna().to_numpy() for s in SITES]
        pos = np.arange(len(SITES)) + (i - 1) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, flierprops={"markersize": 2})
        for patch in bp["boxes"]:
            patch.set_facecolor(RULE_COLORS[rule])
            patch.set_alpha(0.55)
        ax.plot([], [], "s", color=RULE_COLORS[rule], label=RULE_LABELS[rule])
    ax.set_xticks(np.arange(len(SITES)), SITES)
    ax.set(ylabel="bad among accepted (bad accepted / all accepted)", ylim=(0, 1),
           title=f"Share of accepted masks that are bad, umbrella t, {n_seeds} splits (α = {REF_ALPHA}, δ = {REF_DELTA})")
    ax.legend(fontsize=8)
    savefig(fig, "bad_among_accepted.png", files)


# --------------------------------------------------------------------------- review
def autosize_fast(writer, sample_rows: int = 300) -> None:
    for ws in writer.book.worksheets:
        for col in ws.iter_cols(min_row=1, max_row=min(ws.max_row, sample_rows)):
            width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)


def write_readme(n_seeds: int, runtime: str, files: list[Path]) -> None:
    text = f"""# Repeated-split audit — run_audit.py

Settings: {n_seeds} seeds (ISPY2 split 60/20/20 per seed, splits.py); rules {', '.join(RULES)};
alpha in {ALPHAS}; delta in {DELTAS}; methods umbrella / naive / fixed (t = {FIXED_T}).
Scorer refit on ISPY2 train for every seed and rule. Accept a mask if S = P(good) > t.
Figures use alpha = {REF_ALPHA}, delta = {REF_DELTA} unless stated. Runtime: {runtime}.
Caveat: each seed's ISPY2 test Type 1 comes from about 84-104 bad masks, so the observed
violation rate includes test-set noise, not only the calibration randomness that delta bounds.

## audit_review.xlsx
| Sheet | How it was made | What to check |
|---|---|---|
| in_site | ISPY2 test, per rule x alpha x delta x method: violation rate (Wilson CI over seeds), violation rate expected from test-set noise alone (calibration and test bad scores exchangeable; 20,000 simulations), mean / P90 Type 1, mean Type 2, bad among accepted, cannot-certify rate | Umbrella violation rate <= delta, or close to the noise-only expectation (red = above delta); naive far above |
| shift | Umbrella on DUKE / ISPY1 / NACT: Type 1, violation share, Delta (KS of bad scores, ISPY2 test vs site), KS on all scores, alpha_q, bound-holds share, slack, umbrella vs oracle t, Type 2 at oracle t, bad among accepted | Red = bound holds in < 90% of seeds; orange = violation share > delta |
| delta | Per rule x site: mean Delta (two-sided KS) and Delta_plus (one-sided, site bad masks score higher), each vs its no-shift noise mean / P95 ({NOISE_SIMS:,} uniform simulations with the same sample sizes); share of seeds with shift detected (statistic > noise P95); share of seeds where each bound holds; mean slack | Delta_plus bound still holds (red if < 90%) with less slack; which sites show a real shift beyond noise |
| per_seed | The long table (one row per seed x rule x alpha x delta x method x site) | Raw data |

## Figures
| File | How it was made | What to check |
|---|---|---|
| type1_spread_ispy2_<rule>.png | Type 1 on ISPY2 test over seeds per method | Umbrella mostly below alpha |
| violation_rate.png | In-site violation rate per method and rule, panels per alpha | Umbrella bars at or under delta |
| tradeoff.png | Umbrella mean Type 2 vs alpha, band = 10th-90th percentile | Cost of safety per rule |
| shift_type1_<rule>.png | Umbrella Type 1 per site over seeds | Sites whose box sits above alpha |
| prop32_check_<rule>.png | Site Type 1 vs alpha_q = alpha + Delta, y = x line | Points below the line (bound holds) |
| prop32_check_plus_<rule>.png | Same with alpha_q_plus = alpha + Delta_plus | Points closer to the line than with Delta, still below it |
| delta_vs_unlabelled_ks.png | Delta (needs labels) vs KS on all scores (label-free) | Whether a label-free shift measure tracks Delta |
| delta_vs_noise.png | Delta and Delta_plus over seeds per rule and site, with noise mean (solid) and P95 (dashed) | Boxes above the dashed line = shift beyond sampling noise |
| bad_among_accepted.png | Share of accepted masks that are bad, per site and rule | Effect of the site bad rate on what users see |
"""
    path = REVIEW_DIR / "README.md"
    path.write_text(text)
    files.append(path)


def review(ps: pd.DataFrame, runtime: str) -> None:
    from labels import ORANGE, RED, write_sheet

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    n_seeds = ps.seed.nunique()
    ins, sh = in_site_table(ps), shift_table(ps)
    files: list[Path] = []
    xlsx = REVIEW_DIR / "audit_review.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        vr = "Violation rate (share of seeds with Type 1 > alpha)"
        write_sheet(w, "in_site", ins.round(4), [(ins[vr] > ins.delta, [vr], RED)])
        write_sheet(w, "shift", sh.round(4), [
            (sh["Share of seeds with Type 1 > alpha"] > sh.delta, ["Share of seeds with Type 1 > alpha"], ORANGE),
            (sh["Share of seeds where bound holds"] < 0.9, ["Share of seeds where bound holds"], RED)])
        dt = delta_table(ps)
        write_sheet(w, "delta", dt.round(4), [
            (dt["Bound holds, Delta_plus (share)"] < 0.9, ["Bound holds, Delta_plus (share)"], RED),
            (dt["Bound holds, Delta (share)"] < 0.9, ["Bound holds, Delta (share)"], RED)],
            title=f"Delta (two-sided KS) and Delta_plus (one-sided) vs no-shift noise; umbrella, alpha {REF_ALPHA}, delta {REF_DELTA}")
        ps.round(5).to_excel(w, sheet_name="per_seed", index=False)
        autosize_fast(w)
    files.append(xlsx)

    for rule in RULES:
        fig_type1_spread(ps, rule, n_seeds, files)
    fig_violation_rate(ins, n_seeds, files)
    fig_tradeoff(ps, files)
    for rule in RULES:
        fig_shift_type1(ps, rule, n_seeds, files)
        fig_prop32(ps, rule, files)
        fig_prop32(ps, rule, files, plus=True)
    fig_delta_vs_ks(ps, files)
    fig_delta_vs_noise(ps, files)
    fig_bad_among_accepted(ps, n_seeds, files)
    write_readme(n_seeds, runtime, files)

    pd.set_option("display.width", 250)
    show = ins[(ins.alpha == REF_ALPHA) & (ins.delta == REF_DELTA)]
    print(f"\nIn-site (ISPY2 test), alpha={REF_ALPHA}, delta={REF_DELTA}:")
    print(show[["Rule", "Method", "Cannot certify (share)", "Violation rate (share of seeds with Type 1 > alpha)",
                "Mean Type 1", "P90 Type 1", "Mean Type 2", "Mean bad among accepted"]].round(3).to_string(index=False))
    print("\nUmbrella violation rate on ISPY2 test, all settings:")
    print(ins[ins.Method == "umbrella"].pivot_table(index=["Rule", "alpha"], columns="delta",
                                                     values="Violation rate (share of seeds with Type 1 > alpha)").round(3).to_string())
    s = sh[(sh.alpha == REF_ALPHA) & (sh.delta == REF_DELTA)]
    print(f"\nShift sites (umbrella), alpha={REF_ALPHA}, delta={REF_DELTA}:")
    print(s[["Rule", "Site", "Mean Type 1", "Share of seeds with Type 1 > alpha", "Mean Delta (KS, bad scores)",
             "Mean KS, all scores", "Share of seeds where bound holds", "Mean slack (alpha_q - Type 1)",
             "Mean umbrella t", "Mean oracle t", "Mean Type 2 (umbrella)", "Mean Type 2 at oracle t",
             "Mean bad among accepted"]].round(3).to_string(index=False))
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--fresh", action="store_true", help="delete cached per-seed results first")
    parser.add_argument("--review-only", action="store_true", help="rebuild the review from per_seed.csv")
    args = parser.parse_args()

    start = time.perf_counter()
    info_path = OUT_DIR / "run_info.json"
    if args.review_only:
        ps = pd.read_csv(OUT_DIR / "per_seed.csv")
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        runtime = info.get("runtime", "unknown (review rebuilt from per_seed.csv)")
    else:
        ps = run_all(args.seeds, args.jobs, args.fresh)
        run_time = time.perf_counter() - start
        runtime = (f"{run_time:.1f} s for {ps.seed.nunique()} seeds with {args.jobs} jobs "
                   f"({'fresh' if args.fresh else 'resumed; cached seeds not re-run'})")
        info_path.write_text(json.dumps({"runtime": runtime, "seeds": int(ps.seed.nunique()), "rows": len(ps)},
                                        indent=2))
        print(f"\nSeed runs: {runtime} ({len(ps):,} rows)")
    review(ps, runtime)
    print(f"Total runtime: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
