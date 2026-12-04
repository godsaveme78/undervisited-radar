#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads each snapshot JSON in the input directory and writes one
{"ranked": [...]} answer per snapshot to the output directory.

Model: for every game under 25,000 visits, fit an OLS line to
log(daily_visits + 1) over its nonzero days. The slope only means
growth when the fit is tight (high R^2): a steep slope with a low
R^2 is a collapsing game, while a moderate slope with R^2 >= 0.8
keeps compounding. A lookup table (median future-daily / level,
fitted on the 12 training snapshots) converts (slope bin, R^2 band)
into a projected 30-day coverage of the gap to 100,000 visits,
adjusted by a quality factor from favorites rate and session length.
A weak-retention discount halves that factor for games players
neither favorite (favorites rate under 70% of the snapshot median)
nor stay in (sessions under half the median): such growth rarely
sustains a breakout, and without the discount viral weeks kept
ranking those games above solid growers. The platform drift of big
games (median log-ratio, last vs first day) classifies the week
(viral / normal / quiet) and sets how many picks are allowed, and
a hard gate empties the list in a strongly falling week with no
convincing candidate.

Python 3.13 standard library only. No network, no randomness,
fully deterministic.
"""

import json
import math
import os
import sys

SLOPE_BINS = [-0.5, -0.05, 0.02, 0.06, 0.10, 0.14, 0.18, 0.25, 0.5]
R2_BANDS = [0.0, 0.5, 0.8, 1.01]

# Median fut_ratio (future daily visits / level) per (slope bin, R2 band),
# fitted on the 12 training snapshots.
MED = {
    (0, 0): 0.3574, (0, 1): 0.4975, (0, 2): 0.4383,
    (1, 0): 0.8990, (1, 1): 0.6904,
    (2, 0): 1.0826, (2, 1): 1.2713, (2, 2): 0.9542,
    (3, 0): 0.5734, (3, 1): 1.4795, (3, 2): 2.0302,
    (4, 0): 0.4583, (4, 1): 3.1799, (4, 2): 2.5660,
    (5, 0): 0.3423, (5, 1): 0.2316, (5, 2): 3.1458,
    (6, 0): 0.1479, (6, 1): 0.1520, (6, 2): 7.4360,
    (7, 0): 0.6215, (7, 1): 0.1763, (7, 2): 18.4984,
}
BAND_MED = {0: 0.8727, 1: 0.7571, 2: 0.7510}


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def slope_r2(nz):
    """OLS slope and R^2 of log(v+1) vs day index over nonzero days."""
    if len(nz) < 2:
        return 0.0, 0.0
    xs = [float(i) for i, _ in nz]
    ys = [math.log(v + 1.0) for _, v in nz]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0.0 or syy == 0.0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy)
    return slope, clamp(r2, 0.0, 1.0)


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])

    # Snapshot-level medians over ALL games.
    fs_all = [g.get("favorites", 0) / max(1, g.get("visits", 0)) for g in games]
    ss_all = [g.get("avg_session_min", 0.0) for g in games]
    med_fs = median(fs_all) if fs_all else 0.0
    med_ss = median(ss_all) if ss_all else 0.0

    # Platform drift from big games (visits >= 25,000).
    big = [g for g in games if g.get("visits", 0) >= 25000]
    if big:
        last = len(big[0].get("daily_visits", [])) - 1
        if last < 0:
            dsum, dmed = 1.0, 0.0
        else:
            first_sum = sum(g.get("daily_visits", [0])[0] for g in big)
            last_sum = sum(
                g.get("daily_visits", [0])[last]
                if len(g.get("daily_visits", [])) > last else 0
                for g in big
            )
            dsum = last_sum / max(1, first_sum)
            ratios = []
            for g in big:
                daily = g.get("daily_visits", [])
                if len(daily) > last:
                    ratios.append(math.log((daily[last] + 1.0) / (daily[0] + 1.0)))
            dmed = median(ratios) if ratios else 0.0
    else:
        dsum, dmed = 1.0, 0.0
    _ = dsum  # computed for diagnostics; the week type uses dmed only.

    candidates = []  # (cover, nz_count, game_id)
    for g in games:
        visits = g.get("visits", 0)
        if visits >= 25000:
            continue
        daily = g.get("daily_visits", []) or []
        nz = [(i, v) for i, v in enumerate(daily) if v > 0]
        slope, r2 = slope_r2(nz)

        if nz:
            last3 = sum(daily[-3:]) / len(daily[-3:])
            nz_vals = [v for _, v in nz]
            med5 = median(nz_vals[-5:])
            level = min(last3, 3.0 * med5)
        else:
            level = 0.0

        fs = (g.get("favorites", 0) / max(1, visits)) / med_fs if med_fs else 1.0
        ss = g.get("avg_session_min", 0.0) / med_ss if med_ss else 1.0
        gap = 100000 - visits
        q = clamp(fs, 0.7, 1.4) ** 0.4 * clamp(ss, 0.8, 1.3) ** 0.4
        # Weak-retention discount: a game players neither favorite
        # (favorites rate under 70% of the snapshot median) nor stay in
        # (sessions under half the median) rarely sustains a breakout,
        # however fast it is growing right now. The plain q factor only
        # ever cut cover by ~20% for such games, so viral weeks kept
        # ranking them above solid growers. Halving q demotes them.
        if fs < 0.7 or ss < 0.5:
            q *= 0.5

        if slope < -0.5:
            sb = 0
        elif slope >= 0.5:
            sb = 7
        else:
            sb = 7
            for k in range(8):
                if SLOPE_BINS[k] <= slope < SLOPE_BINS[k + 1]:
                    sb = k
                    break
        rb = 2
        for k in range(3):
            if R2_BANDS[k] <= r2 < R2_BANDS[k + 1]:
                rb = k
                break
        m = MED.get((sb, rb), BAND_MED[rb])

        if len(nz) >= 5:
            cover = level * m * 30.0 * q / gap if gap > 0 else 0.0
        else:
            last = daily[-1] if daily else 0
            base = last * 120.0 * q / gap if gap > 0 else 0.0
            cover = base if (fs > 1.0 and ss > 1.0) else base * 0.3
        candidates.append((cover, len(nz), str(g.get("id"))))

    # Week type from platform drift.
    if dmed > 0.25:
        maxn, threshold, nlaunch = 10, 0.6, 3
    elif dmed > 0.0:
        maxn, threshold, nlaunch = 7, 0.6, 2
    else:
        maxn, threshold, nlaunch = 4, 0.6, 0

    main = sorted(
        (c for c in candidates if c[1] >= 5 and c[0] >= threshold),
        key=lambda c: (-c[0], c[2]),
    )
    launch = sorted(
        (c for c in candidates if c[1] < 5 and c[0] >= threshold),
        key=lambda c: (-c[0], c[2]),
    )
    picks = [c[2] for c in main[:maxn]]
    for c in launch[:nlaunch]:
        if len(picks) >= maxn:
            break
        picks.append(c[2])

    # No-breakout gate: a strongly falling week with no convincing
    # candidate scores better empty than with weak picks.
    if dmed < -0.18:
        top = max((c[0] for c in candidates), default=None)
        if top is None or top < 2.5:
            picks = []

    return {"ranked": picks[:10]}


def main(argv):
    input_dir = argv[1] if len(argv) > 1 else "/input"
    output_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        answer = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main(sys.argv)
