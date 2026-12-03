"""Neyman–Pearson umbrella threshold for accepting automatic masks, plus two baselines.

Scores S = P(good mask) come from scorer.py; a mask is accepted if S > t.
Bad masks are Neyman–Pearson class 0; Type 1 error = share of bad masks accepted (S > t),
Type 2 error = share of good masks rejected (S <= t).

Umbrella (Tong, Feng & Li 2018): with n calibration bad-mask scores T(1) <= ... <= T(n),
    v(k) = P(Binomial(n, 1 - alpha) >= k)   is an upper bound on P(Type 1 of t = T(k) > alpha);
    k* = smallest k with v(k) <= delta,  t = T(k*).
It exists only if n >= n_min = ceil(log(delta) / log(1 - alpha)).
Baselines: fixed t = 0.5; naive t = T(ceil((1 - alpha) n)) (no safety margin).

    python umbrella.py --review [--seed 0] [--n-sims 10000]

The review runs the simulation sanity check and a single-seed run on the real scores, and
writes outputs/umbrella/review/.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from config import OUTPUT_DIR  # noqa: E402

ALPHAS = (0.05, 0.1, 0.2)
DELTAS = (0.05, 0.1)
METHODS = ("umbrella", "naive", "fixed")
FIXED_T = 0.5
OUT_DIR = OUTPUT_DIR / "umbrella"
REVIEW_DIR = OUT_DIR / "review"
DPI = 150


# --------------------------------------------------------------------------- core
def n_min(alpha: float, delta: float) -> int:
    """Smallest number of calibration bad masks for which the umbrella threshold exists."""
    return math.ceil(math.log(delta) / math.log(1 - alpha))


def v(k, n: int, alpha: float):
    """P(Binomial(n, 1 - alpha) >= k): bound on P(Type 1 > alpha) for t = T(k)."""
    return stats.binom.sf(np.asarray(k) - 1, n, 1 - alpha)


def umbrella_k(n: int, alpha: float, delta: float) -> int | None:
    """k* = smallest k in 1..n with v(k) <= delta, or None if there is none (n < n_min)."""
    if n < 1:
        return None
    ks = np.arange(1, n + 1)
    ok = np.flatnonzero(v(ks, n, alpha) <= delta)
    return int(ks[ok[0]]) if len(ok) else None


def naive_k(n: int, alpha: float) -> int:
    return min(max(math.ceil((1 - alpha) * n), 1), n)


@dataclass
class Threshold:
    method: str
    t: float | None
    n: int
    k: int | None = None
    n_min: int | None = None
    v_k: float | None = None
    reason: str = ""

    @property
    def certified(self) -> bool:
        return self.t is not None


def umbrella_threshold(cal_bad_scores, alpha: float, delta: float) -> Threshold:
    """Umbrella threshold from the calibration bad-mask scores; t is None if it cannot certify."""
    s = np.sort(np.asarray(cal_bad_scores, dtype=float))
    n, nm = len(s), n_min(alpha, delta)
    k = umbrella_k(n, alpha, delta)
    if k is None:
        return Threshold("umbrella", None, n, None, nm, None,
                         f"cannot certify: n = {n} calibration bad masks < n_min = {nm}")
    return Threshold("umbrella", float(s[k - 1]), n, k, nm, float(v(k, n, alpha)))


def naive_threshold(cal_bad_scores, alpha: float) -> Threshold:
    """Calibration share of bad masks accepted <= alpha, with no safety margin."""
    s = np.sort(np.asarray(cal_bad_scores, dtype=float))
    n = len(s)
    if n == 0:
        return Threshold("naive", None, 0, reason="no calibration bad masks")
    k = naive_k(n, alpha)
    return Threshold("naive", float(s[k - 1]), n, k, None, float(v(k, n, alpha)))


def fixed_threshold(cal_bad_scores=None) -> Threshold:
    n = 0 if cal_bad_scores is None else len(cal_bad_scores)
    return Threshold("fixed", FIXED_T, n)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


ERROR_KEYS = ("bad_accepted", "good_rejected", "n_accepted", "type1", "type1_lo", "type1_hi", "type2",
              "type2_lo", "type2_hi", "bad_among_accepted", "baa_lo", "baa_hi")


def error_rates(scores, labels_bad, t: float | None) -> dict:
    """Type 1 (bad with S > t), Type 2 (good with S <= t) and bad among accepted
    (bad accepted / all accepted), with counts and 95% Wilson CIs."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels_bad, dtype=int)
    n_bad, n_good = int((y == 1).sum()), int((y == 0).sum())
    out = {"n_bad": n_bad, "n_good": n_good}
    if t is None:
        return {**out, **{k: math.nan for k in ERROR_KEYS}}
    accepted = s > t
    bad_acc = int((accepted & (y == 1)).sum())
    good_rej = int((~accepted & (y == 0)).sum())
    n_acc = int(accepted.sum())
    t1_lo, t1_hi = wilson(bad_acc, n_bad)
    t2_lo, t2_hi = wilson(good_rej, n_good)
    baa_lo, baa_hi = wilson(bad_acc, n_acc)
    return {**out, "bad_accepted": bad_acc, "good_rejected": good_rej, "n_accepted": n_acc,
            "type1": bad_acc / n_bad if n_bad else math.nan, "type1_lo": t1_lo, "type1_hi": t1_hi,
            "type2": good_rej / n_good if n_good else math.nan, "type2_lo": t2_lo, "type2_hi": t2_hi,
            "bad_among_accepted": bad_acc / n_acc if n_acc else math.nan, "baa_lo": baa_lo, "baa_hi": baa_hi}


# --------------------------------------------------------------------------- simulation
SIM_DIST = stats.beta(2, 5)   # bad-mask scores; true Type 1 of t = 1 - F(t)
SIM_NS = (30, 100)


def simulate(n: int, alpha: float, delta: float, n_sims: int = 10_000, seed: int = 0,
             dist=SIM_DIST) -> dict[str, np.ndarray | None]:
    """True Type 1 of each method over n_sims simulated calibration sets of n bad-mask scores.

    Returns {method: array of true Type 1 (length n_sims)}; umbrella is None if n < n_min.
    """
    rng = np.random.default_rng(seed)
    cal = np.sort(dist.rvs(size=(n_sims, n), random_state=rng), axis=1)
    out: dict[str, np.ndarray | None] = {}
    k = umbrella_k(n, alpha, delta)
    out["umbrella"] = None if k is None else dist.sf(cal[:, k - 1])
    out["naive"] = dist.sf(cal[:, naive_k(n, alpha) - 1])
    out["fixed"] = np.full(n_sims, dist.sf(FIXED_T))
    return out


def simulation_table(n_sims: int = 10_000, seed: int = 0, margin: float = 0.01):
    """Violation rate (true Type 1 > alpha) per method, n, alpha, delta; plus the raw draws."""
    rows, draws = [], {}
    for n in SIM_NS:
        for alpha in ALPHAS:
            for delta in DELTAS:
                res = simulate(n, alpha, delta, n_sims, seed)
                draws[(n, alpha, delta)] = res
                for method in METHODS:
                    t1 = res[method]
                    rate = math.nan if t1 is None else float(np.mean(t1 > alpha))
                    if method == "umbrella":
                        status = ("n < n_min: returns None (expected)" if t1 is None
                                  else "PASS" if rate <= delta + margin else "FAIL")
                    else:
                        status = "baseline (no guarantee)"
                    rows.append({"n calibration bad": n, "alpha": alpha, "delta": delta, "n_min": n_min(alpha, delta),
                                 "Method": method, "Violation rate P(Type 1 > alpha)": rate,
                                 "Mean true Type 1": math.nan if t1 is None else float(np.mean(t1)),
                                 "v(k*) (theory)": float(v(umbrella_k(n, alpha, delta), n, alpha))
                                 if method == "umbrella" and t1 is not None else math.nan,
                                 "Simulations (n)": n_sims, "Result": status})
    return pd.DataFrame(rows), draws


# --------------------------------------------------------------------------- real-data run
RULES = {"bad_dice": "Dice rule (main)", "bad_rad": "Radiologist rule (clinical)",
         "bad_hd95": "HD95 rule (sensitivity)"}
REF_ALPHA, REF_DELTA = 0.1, 0.05
SITES = ("ISPY2 test", "DUKE", "ISPY1", "NACT")
METHOD_COLORS = {"umbrella": "#d62728", "naive": "#ff7f0e", "fixed": "#7f7f7f"}


def site_mask(df: pd.DataFrame, rule: str, site: str) -> pd.Series:
    if site == "ISPY2 test":
        return df[f"split_{rule}"] == "test"
    return df["collection"] == site


def real_run(seed: int):
    from scorer import fit, load_data, score
    from splits import split_column, split_ispy2

    df, info = load_data()
    thr_rows, err_rows, thresholds = [], [], {}
    for rule in RULES:
        splits = split_ispy2(df, rule, seed)
        df[f"split_{rule}"] = split_column(df, splits)
        model = fit(df[df[f"split_{rule}"] == "train"], rule)
        df[f"S_{rule}"] = score(model, df)
        cal = df[(df[f"split_{rule}"] == "calibration") & (df[rule] == 1)]
        cal_bad = cal[f"S_{rule}"].to_numpy()
        for alpha in ALPHAS:
            for delta in DELTAS:
                ths = {"umbrella": umbrella_threshold(cal_bad, alpha, delta),
                       "naive": naive_threshold(cal_bad, alpha), "fixed": fixed_threshold(cal_bad)}
                thresholds[(rule, alpha, delta)] = ths
                u = ths["umbrella"]
                thr_rows.append({"Rule": rule, "alpha": alpha, "delta": delta,
                                 "Calibration bad masks (n)": u.n, "n_min": u.n_min, "k*": u.k,
                                 "v(k*)": u.v_k, "t umbrella": u.t, "t naive": ths["naive"].t,
                                 "k naive": ths["naive"].k, "v(k naive)": ths["naive"].v_k, "t fixed": FIXED_T,
                                 "Status": "certified" if u.certified else u.reason})
                for method, th in ths.items():
                    for site in SITES:
                        m = site_mask(df, rule, site) & df[rule].notna()
                        e = error_rates(df.loc[m, f"S_{rule}"], df.loc[m, rule], th.t)
                        err_rows.append({"Rule": rule, "alpha": alpha, "delta": delta, "Method": method,
                                         "Site": site, "t": th.t, **e})
    return df, info, pd.DataFrame(thr_rows), pd.DataFrame(err_rows), thresholds


# --------------------------------------------------------------------------- figures
def savefig(fig, name: str, files: list[Path], rect=(0, 0, 1, 1)) -> None:
    path = REVIEW_DIR / name
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    files.append(path)


def fig_sanity_violation(sim: pd.DataFrame, n_sims: int, files) -> None:
    fig, axes = plt.subplots(len(SIM_NS), len(ALPHAS), figsize=(13, 7.5), sharey=True)
    width = 0.25
    for i, n in enumerate(SIM_NS):
        for j, alpha in enumerate(ALPHAS):
            ax = axes[i][j]
            for d_i, delta in enumerate(DELTAS):
                for m_i, method in enumerate(METHODS):
                    r = sim[(sim["n calibration bad"] == n) & (sim.alpha == alpha) & (sim.delta == delta)
                            & (sim.Method == method)].iloc[0]
                    val = r["Violation rate P(Type 1 > alpha)"]
                    x = d_i + (m_i - 1) * width
                    if np.isnan(val):
                        ax.text(x, 0.02, "n<n_min", rotation=90, ha="center", va="bottom", fontsize=7)
                    else:
                        ax.bar(x, val, width, color=METHOD_COLORS[method],
                               label=method if (d_i == 0) else None)
                ax.hlines(delta, d_i - 1.6 * width, d_i + 1.6 * width, colors="k", linestyles="--", lw=1.2)
            ax.set_xticks(range(len(DELTAS)), [f"δ = {d}" for d in DELTAS])
            ax.set(title=f"n = {n}, α = {alpha} (n_min = {n_min(alpha, 0.05)} / {n_min(alpha, 0.1)})",
                   ylim=(0, 1.05))
            if j == 0:
                ax.set_ylabel("violation rate P(true Type 1 > α)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=METHOD_COLORS[m]) for m in METHODS]
               + [plt.Line2D([], [], color="k", ls="--")],
               labels=[*METHODS, "δ"], loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Simulation: bad-mask scores ~ Beta(2, 5), {n_sims:,} calibration sets per setting; "
                 f"dashed line = δ")
    savefig(fig, "sanity_violation.png", files, rect=(0, 0.05, 1, 1))


def fig_sanity_spread(draws: dict, n_sims: int, files) -> None:
    n, alpha = 100, 0.1
    data, labels = [], []
    for delta in DELTAS:
        data.append(draws[(n, alpha, delta)]["umbrella"])
        labels.append(f"umbrella\nδ = {delta}")
    data += [draws[(n, alpha, DELTAS[0])]["naive"], draws[(n, alpha, DELTAS[0])]["fixed"]]
    labels += ["naive", "fixed (t = 0.5)"]
    fig, ax = plt.subplots(figsize=(8, 5))
    parts = ax.violinplot(data[:3], positions=range(1, 4), showmedians=True)
    for body, c in zip(parts["bodies"], ["#d62728", "#e377c2", "#ff7f0e"]):
        body.set_facecolor(c)
        body.set_alpha(0.5)
    ax.scatter([4], [data[3][0]], color=METHOD_COLORS["fixed"], s=60, zorder=3)
    ax.axhline(alpha, color="k", ls="--", lw=1.2, label=f"α = {alpha}")
    for pos, d in zip(range(1, 5), data):
        ax.text(pos, ax.get_ylim()[1] * 0.97 if pos < 4 else d[0] + 0.01,
                f"viol. {np.mean(d > alpha):.3f}", ha="center", va="top" if pos < 4 else "bottom", fontsize=8)
    ax.set_xticks(range(1, 5), labels)
    ax.set(ylabel="true Type 1 error (share of bad masks accepted)",
           title=f"Spread of true Type 1 over {n_sims:,} simulations (n = {n}, α = {alpha})")
    ax.legend()
    savefig(fig, "sanity_type1_spread.png", files)


def fig_thresholds_on_scores(df: pd.DataFrame, thresholds: dict, rule: str, files) -> None:
    cal = df[df[f"split_{rule}"] == "calibration"]
    ths = thresholds[(rule, REF_ALPHA, REF_DELTA)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.linspace(0, 1, 31)
    good, bad = cal.loc[cal[rule] == 0, f"S_{rule}"], cal.loc[cal[rule] == 1, f"S_{rule}"]
    ax.hist(good, bins=bins, alpha=0.55, color="#1f77b4", label=f"good (n={len(good)})")
    ax.hist(bad, bins=bins, alpha=0.55, color="#d62728", label=f"bad (n={len(bad)})")
    for method, th in ths.items():
        if th.t is not None:
            ax.axvline(th.t, color=METHOD_COLORS[method], lw=2, ls="-" if method == "umbrella" else "--",
                       label=f"{method}: t = {th.t:.3f}" + (f" (k*={th.k}/{th.n})" if method == "umbrella" else ""))
    ax.set(xlabel="S = P(good mask); accept if S > t", ylabel="masks (n)",
           title=f"ISPY2 calibration scores and thresholds, {RULES[rule]}\nα = {REF_ALPHA}, δ = {REF_DELTA}")
    ax.legend(fontsize=8)
    savefig(fig, f"thresholds_on_scores_{rule}.png", files)


def fig_type1_by_site(err: pd.DataFrame, rule: str, files) -> None:
    e = err[(err.Rule == rule) & (err.alpha == REF_ALPHA) & (err.delta == REF_DELTA)]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(SITES))
    for m_i, method in enumerate(METHODS):
        sub = e[e.Method == method].set_index("Site").reindex(SITES)
        xs = x + (m_i - 1) * 0.22
        ax.errorbar(xs, sub["type1"], yerr=[sub["type1"] - sub["type1_lo"], sub["type1_hi"] - sub["type1"]],
                    fmt="o", capsize=4, color=METHOD_COLORS[method], ms=7 if method == "umbrella" else 5,
                    label=method)
    nb = e[e.Method == "umbrella"].set_index("Site").reindex(SITES)["n_bad"]
    ax.axhline(REF_ALPHA, color="k", ls="--", lw=1.2, label=f"α = {REF_ALPHA}")
    ax.set_xticks(x, [f"{s}\n(bad n={int(n)})" for s, n in zip(SITES, nb)])
    ax.set(ylabel="Type 1 error (share of bad masks accepted)", ylim=(0, 1),
           title=f"Type 1 by site with 95% Wilson CIs, {RULES[rule]}\n(α = {REF_ALPHA}, δ = {REF_DELTA}; "
                 f"threshold from ISPY2 calibration, seed 0)")
    ax.legend(fontsize=8)
    savefig(fig, f"type1_by_site_{rule}.png", files)


def fig_tradeoff(err: pd.DataFrame, rule: str, files) -> None:
    e = err[(err.Rule == rule) & (err.Site == "ISPY2 test")]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for delta, ls in zip(DELTAS, ("-", "--")):
        sub = e[(e.Method == "umbrella") & (e.delta == delta)].sort_values("alpha")
        ax.errorbar(sub["alpha"], sub["type2"], yerr=[sub["type2"] - sub["type2_lo"], sub["type2_hi"] - sub["type2"]],
                    fmt="o" + ls, capsize=4, color="#d62728", alpha=1 if delta == 0.05 else 0.6,
                    label=f"umbrella, δ = {delta}")
    sub = e[(e.Method == "naive") & (e.delta == DELTAS[0])].sort_values("alpha")
    ax.plot(sub["alpha"], sub["type2"], "s:", color=METHOD_COLORS["naive"], label="naive (no guarantee)")
    ng = int(e["n_good"].iloc[0])
    ax.set(xlabel="α (target Type 1)", ylabel="Type 2 error (share of good masks rejected)", xticks=ALPHAS,
           ylim=(0, 1), title=f"Cost of safety on ISPY2 test (good n = {ng}), {RULES[rule]}")
    ax.legend(fontsize=8)
    savefig(fig, f"tradeoff_{rule}.png", files)


# --------------------------------------------------------------------------- review
def write_readme(seed: int, n_sims: int, files: list[Path]) -> None:
    text = f"""# Umbrella review — umbrella.py --review

Settings: seed {seed}; label rules {', '.join(RULES)}; alpha in {ALPHAS}; delta in {DELTAS};
accept a mask if S = P(good) > t; Type 1 = share of bad masks accepted, Type 2 = share of good
masks rejected; 95% Wilson confidence intervals. Thresholds come from the ISPY2 calibration bad
masks only (splits.py, seed {seed}); the scorer is fitted on ISPY2 train (scorer.py).
Simulation: bad-mask scores ~ Beta(2, 5), {n_sims:,} calibration sets per setting, n in {SIM_NS}.
Single split only: results vary with the split (repeated splits are the next step).

## umbrella_review.xlsx
| Sheet | How it was made | What to check |
|---|---|---|
| summary | Key checks and Type 1 at the umbrella t (alpha {REF_ALPHA}, delta {REF_DELTA}) per rule and site | CHECK rows |
| sanity_simulation | Violation rate P(true Type 1 > alpha) per method and setting | Umbrella <= delta (+0.01); naive about 0.5; red = FAIL |
| thresholds | n calibration bad, n_min, k*, v(k*), t for each method | Red = cannot certify; v(k*) <= delta |
| errors | Type 1 / Type 2 / bad among accepted (bad accepted / all accepted) with Wilson CIs and counts per rule, alpha, delta, method, site | Red = Type 1 above alpha (one split: some exceedance is expected by chance, up to about delta of splits) |
| per_case | patient_id, collection, split per rule, labels, S per rule, accept under the umbrella t (alpha {REF_ALPHA}, delta {REF_DELTA}) | Spot checks |

## Figures
| File | How it was made | What to check |
|---|---|---|
| sanity_violation.png | Violation rate per method; panels per (n, alpha); dashed line = delta | Umbrella bars under the line |
| sanity_type1_spread.png | Distribution of true Type 1 (n = 100, alpha = 0.1) | Umbrella mass below alpha; naive centred on alpha |
| thresholds_on_scores_<rule>.png | ISPY2 calibration S histograms with the three thresholds | Umbrella t above naive t (safety margin) |
| type1_by_site_<rule>.png | Type 1 per site with CIs, three methods | Shift sites above alpha = guarantee broken by shift |
| tradeoff_<rule>.png | Type 2 on ISPY2 test against alpha | How many good masks safety costs |
"""
    path = REVIEW_DIR / "README.md"
    path.write_text(text)
    files.append(path)


def review(seed: int, n_sims: int) -> None:
    from openpyxl.styles import PatternFill

    from labels import RED, autosize, write_sheet

    GREEN = PatternFill("solid", fgColor="D9EAD3")

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Simulation ({n_sims:,} sets per setting) ...")
    sim, draws = simulation_table(n_sims, seed)
    print("Real-data run ...")
    df, info, thr, err, thresholds = real_run(seed)

    # summary
    umb_sim = sim[sim.Method == "umbrella"]
    n_fail = int((umb_sim.Result == "FAIL").sum())
    naive_sim = sim[(sim.Method == "naive")]["Violation rate P(Type 1 > alpha)"]
    n_uncert = int((thr.Status != "certified").sum())
    rows = [
        {"Item": "Simulation: umbrella settings FAIL (n)", "Value": n_fail, "Status": "OK" if n_fail == 0 else "CHECK"},
        {"Item": "Simulation: umbrella max violation rate - delta (certifiable settings)",
         "Value": round(float((umb_sim["Violation rate P(Type 1 > alpha)"] - umb_sim.delta).max()), 4), "Status": "OK"},
        {"Item": "Simulation: naive violation rate, min / max",
         "Value": f"{naive_sim.min():.3f} / {naive_sim.max():.3f}", "Status": "OK"},
        {"Item": "Real data: (rule, alpha, delta) settings that cannot certify (n)", "Value": n_uncert,
         "Status": "OK" if n_uncert == 0 else "CHECK"},
        {"Item": "Rows used / excluded", "Value": f"{info['rows used']} / {', '.join(info['excluded (exclude == 1)'])}",
         "Status": "OK"},
    ]
    ref = err[(err.alpha == REF_ALPHA) & (err.delta == REF_DELTA) & (err.Method == "umbrella")]
    for _, r in ref.iterrows():
        rows.append({"Item": f"Type 1 umbrella (α={REF_ALPHA}, δ={REF_DELTA}), {r.Rule}, {r.Site}",
                     "Value": f"{r.type1:.3f} [{r.type1_lo:.3f}, {r.type1_hi:.3f}] ({r.bad_accepted}/{r.n_bad})",
                     "Status": "OK" if r.type1 <= REF_ALPHA else "CHECK"})
    summary = pd.DataFrame(rows)

    # per-case
    accept_cols = {}
    for rule in RULES:
        t = thresholds[(rule, REF_ALPHA, REF_DELTA)]["umbrella"].t
        accept_cols[f"accept_{rule}"] = (df[f"S_{rule}"] > t).astype(int) if t is not None else pd.NA
    label_cols = [c for c in df.columns if c.startswith("bad_")]
    per_case = pd.concat([df[["patient_id", "collection", *[f"split_{r}" for r in RULES], *label_cols,
                              *[f"S_{r}" for r in RULES]]], pd.DataFrame(accept_cols, index=df.index)], axis=1)
    per_case.to_csv(OUT_DIR / "per_case.csv", index=False)
    thr.to_csv(OUT_DIR / "thresholds.csv", index=False)
    err.to_csv(OUT_DIR / "errors.csv", index=False)

    err_x = err.rename(columns={
        "t": "t", "n_bad": "Bad masks (n)", "n_good": "Good masks (n)", "bad_accepted": "Bad accepted (n)",
        "good_rejected": "Good rejected (n)", "type1": "Type 1 (bad accepted, share)", "type1_lo": "Type 1 CI low",
        "type1_hi": "Type 1 CI high", "type2": "Type 2 (good rejected, share)", "type2_lo": "Type 2 CI low",
        "type2_hi": "Type 2 CI high", "n_accepted": "Accepted (n)",
        "bad_among_accepted": "Bad among accepted (share)", "baa_lo": "Bad among accepted CI low",
        "baa_hi": "Bad among accepted CI high"})
    files: list[Path] = []
    xlsx = REVIEW_DIR / "umbrella_review.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        write_sheet(w, "summary", summary, [(summary.Status == "CHECK", None, RED)])
        write_sheet(w, "sanity_simulation", sim.round(4), [
            (sim.Result == "FAIL", None, RED), (sim.Result == "PASS", ["Result"], GREEN)])
        write_sheet(w, "thresholds", thr.round(4), [(thr.Status != "certified", None, RED)])
        write_sheet(w, "errors", err_x.round(4), [(err.type1 > err.alpha, None, RED)])
        write_sheet(w, "per_case", per_case.rename(columns={
            "patient_id": "Patient ID", "collection": "Collection",
            **{f"split_{r}": f"Split ({r})" for r in RULES}, **{f"S_{r}": f"S = P(good), {r} (0-1)" for r in RULES},
            **{f"accept_{r}": f"Accept ({r}, umbrella α={REF_ALPHA} δ={REF_DELTA}; 1 = yes)" for r in RULES},
            **{c: f"{c} (1 = bad)" for c in label_cols}}))
        autosize(w)
    files.append(xlsx)

    fig_sanity_violation(sim, n_sims, files)
    fig_sanity_spread(draws, n_sims, files)
    for rule in RULES:
        fig_thresholds_on_scores(df, thresholds, rule, files)
        fig_type1_by_site(err, rule, files)
        fig_tradeoff(err, rule, files)
    write_readme(seed, n_sims, files)

    print("\nSimulation (violation rate P(true Type 1 > alpha)):")
    print(sim.pivot_table(index=["n calibration bad", "alpha", "delta"], columns="Method",
                          values="Violation rate P(Type 1 > alpha)").round(3).to_string())
    print("\nThresholds:")
    print(thr[["Rule", "alpha", "delta", "Calibration bad masks (n)", "n_min", "k*", "v(k*)", "t umbrella",
               "t naive", "Status"]].round(4).to_string(index=False))
    print(f"\nType 1 / Type 2 at alpha={REF_ALPHA}, delta={REF_DELTA}:")
    show = err[(err.alpha == REF_ALPHA) & (err.delta == REF_DELTA)]
    print(show.pivot_table(index=["Rule", "Method"], columns="Site", values="type1")[list(SITES)].round(3).to_string())
    print()
    print(show.pivot_table(index=["Rule", "Method"], columns="Site", values="type2")[list(SITES)].round(3).to_string())
    print("\nReview files:")
    for f in files:
        print(f"  {f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-sims", type=int, default=10_000)
    args = parser.parse_args()
    if not args.review:
        parser.print_help()
        return
    review(args.seed, args.n_sims)


if __name__ == "__main__":
    main()
