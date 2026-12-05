"""Roblox Radar V2 (mean-3 variant): despiked trend + quality prior,
rank-averaged OLS, regime-adaptive list length.

Reads every snapshot in MAKEFUN_INPUT_DIR (default /input) and writes
{"ranked": [...]} for each to MAKEFUN_OUTPUT_DIR (default /output).
Python 3.13 stdlib only. Deterministic: no randomness, no time, no network.
"""

import json
import math
import os
import sys

V1_COLS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15]
N_FEATURES = 21


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n % 2:
        return float(xs[n // 2])
    return (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def _log1p(x):
    return math.log(x + 1.0)


def _safe_log_ratio(num, den):
    """log(num/den) with the denominator floored at 10% of the recent level."""
    if num <= 0.0:
        return 0.0
    den = max(den, 0.1 * num)
    if den <= 0.0:
        return 0.0
    return math.log(num / den)


def _loglin(values):
    """Log-linear slope and R^2 over the nonzero entries of `values`.

    x is the position index, y is log(value). Returns (0.0, 0.0) when fewer
    than two nonzero points exist or the fit is degenerate.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(values) if v > 0]
    if len(pts) < 2:
        return 0.0, 0.0
    n = float(len(pts))
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx <= 0.0:
        return 0.0, 0.0
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    slope = sxy / sxx
    syy = sum((p[1] - my) ** 2 for p in pts)
    if syy <= 0.0:
        return slope, 0.0
    r2 = (sxy * sxy) / (sxx * syy)
    return slope, max(0.0, min(1.0, r2))


def _drift_ratio(daily):
    """last-3 mean / first-3 mean of a raw daily series, denominator floored
    at 10% of the recent level; 1.0 when both ends are zero."""
    last3 = sum(daily[-3:]) / float(len(daily[-3:]))
    first3 = sum(daily[:3]) / float(len(daily[:3]))
    if last3 <= 0.0 and first3 <= 0.0:
        return 1.0
    den = max(first3, 0.1 * last3)
    if den <= 0.0:
        return 1.0
    return last3 / den


def _despike(daily):
    """Cap each day at 3x the median of the positive days."""
    pos = [v for v in daily if v > 0]
    if not pos:
        return [0.0] * len(daily)
    cap = 3.0 * _median(pos)
    return [min(float(v), cap) for v in daily]


def _features(game, med_est, med_all, l3_mode="mean3"):
    raw = [float(v) for v in game["daily_visits"]]
    d = _despike(raw)
    n = len(d)
    nz = [v for v in d if v > 0]
    # V2: L3 is the mean of the last 3 NONZERO despiked days (v1: last day).
    if l3_mode == "lastday":
        l3 = d[-1] if d else 0.0
    else:
        l3 = sum(nz[-3:]) / float(len(nz[-3:])) if nz else 0.0
    first3 = sum(nz[:3]) / float(len(nz[:3])) if nz else 0.0
    visits = float(game["visits"])
    age = float(game.get("days_since_release", 1) or 1)
    fav = float(game.get("favorites", 0))
    sess = float(game.get("avg_session_min", 0.0))

    slope7, r2_7 = _loglin(d[-7:])
    slope14, r2_14 = _loglin(d)
    last7 = d[-7:]
    mono = 0
    for i in range(len(last7) - 1):
        if last7[i + 1] > last7[i]:
            mono += 1
    mono_frac = mono / 6.0 if len(last7) > 1 else 0.0

    pos_raw = [v for v in raw if v > 0]
    spike_ratio = (max(raw) / _median(pos_raw)) if pos_raw else 0.0
    spike_share = (max(raw) / sum(raw)) if sum(raw) > 0 else 0.0

    last7mean = sum(d[-7:]) / float(len(d[-7:]))
    first7mean = sum(d[:7]) / float(len(d[:7]))

    # Post-spike floor ratio: mean of the days after the peak over the mean
    # of the nonzero pre-peak days; neutral 1.0 when the peak is the last day
    # or there are no nonzero pre-peak days.
    peak = 0
    for i in range(1, n):
        if d[i] > d[peak]:
            peak = i
    if peak >= n - 1:
        floor_ratio = 1.0
    else:
        pre = [v for v in d[:peak] if v > 0]
        post = d[peak + 1:]
        if not pre or not post:
            floor_ratio = 1.0
        else:
            floor_ratio = (sum(post) / float(len(post))) / (sum(pre) / float(len(pre)))

    # Decaying projection: 30-day total from L3 at the last-7 slope,
    # slope clamped to [-0.05, 0.25], decay 0.9^t.
    s = max(-0.05, min(0.25, slope7))
    proj = 0.0
    for t in range(1, 31):
        proj += l3 * math.exp(s * t) * (0.9 ** t)
    growth = _safe_log_ratio(l3, first3)
    detrended = growth - (math.log(med_est) if med_est > 0 else 0.0)

    return [
        _log1p(l3),                       # 0
        _log1p(visits),                   # 1
        _log1p(first3),                   # 2
        growth,                           # 3
        slope7,                           # 4
        r2_7,                             # 5
        slope14,                          # 6
        r2_14,                            # 7
        mono_frac,                        # 8
        (fav / visits * 10.0) if visits > 0 else 0.0,  # 9
        sess / 10.0,                      # 10
        math.log(age) if age > 0 else 0.0,             # 11
        len(nz) / float(n),               # 12
        math.log(spike_ratio) if spike_ratio > 0 else 0.0,  # 13
        med_est,                          # 14
        med_all,                          # 15
        _safe_log_ratio(last7mean, first7mean),  # 16
        floor_ratio,                      # 17
        spike_share,                      # 18
        detrended,                        # 19
        _log1p(proj),                     # 20
    ]


def _predict(feats, model):
    cols = model["cols"]
    mean = model["mean"]
    std = model["std"]
    coef = model["coef"]
    total = model["intercept"]
    for j, c in enumerate(cols):
        total += coef[j] * (feats[c] - mean[j]) / std[j]
    return total


def rank_snapshot(data, weights):
    games = data["games"]
    est = [g for g in games if float(g["visits"]) >= 25000]
    med_est = _median([_drift_ratio([float(v) for v in g["daily_visits"]]) for g in est]) if est else 1.0
    med_all = _median([_drift_ratio([float(v) for v in g["daily_visits"]]) for g in games]) if games else 1.0

    eligible = [g for g in games if float(g["visits"]) < 25000]
    if not eligible:
        return []
    # Week-kind list-length policy.
    if med_est < 0.85:
        return []
    if med_est > 1.15:
        k = 10
    elif med_all > 1.05:
        k = 6
    else:
        k = 2

    scored = []
    for g in eligible:
        f = _features(g, med_est, med_all)
        p1 = _predict(f, weights["v1"])
        p2 = _predict(f, weights["v2"])
        scored.append((g["id"], p1, p2))
    # Rank-average of the two OLS models (rank 0 = best), id tie-break.
    avg_rank = {}
    for idx in (1, 2):
        order = sorted(scored, key=lambda s: (-s[idx], s[0]))
        for r, s in enumerate(order):
            avg_rank[s[0]] = avg_rank.get(s[0], 0) + r
    ranked = sorted(scored, key=lambda s: (avg_rank[s[0]], s[0]))
    return [s[0] for s in ranked[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "r", encoding="utf-8") as fh:
        weights = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        case = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ranked = rank_snapshot(data, weights)
        with open(os.path.join(out_dir, case + ".out"), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
