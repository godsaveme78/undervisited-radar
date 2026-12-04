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

Two retention corrections shape that quality factor. First, the
weak-retention discount (v2): a game players neither favorite
(favorites rate under 70% of the snapshot median) nor stay in
(sessions under half the median) rarely sustains a breakout, so its
factor is halved. Graded replacements were all worse (the v2 binary
cut beats every smooth scaling tried: p09 falls 0.91 -> 0.81-0.82),
so the binary cut stays.

Second, the quiet-week steady-grower boost (v3): in a mildly
falling week (-0.18 < drift <= 0) a game with a tight, moderate
climb (R^2 >= 0.8, slope 0.10-0.25) is the kind of grower the
platform dip hides rather than kills, so its cover is multiplied
by 1.5. This catches p04's g18291 (slope 0.110, R^2 0.86, cover
0.43 -> 0.65, a breakout the v2 list missed) without touching any
other week: p04 rises 0.553 -> 0.699 in-sample and in leave-one-
week-out, and the dev mean rises 0.7658 -> 0.7780 (LO-WO 0.7385
-> 0.7507). The boost is deliberately fenced off from collapsing
weeks (drift <= -0.18): unguarded, 1.5x already breaks the
no-breakout gate in p11, and 2.0x breaks p10 too, so the gate
weeks never see boosted covers. Raw threshold cuts and launch
picks in quiet weeks were re-tested for v3 and rejected again
(they demote p01/p02 to 0.47/0.39).

The platform drift of big games (median log-ratio, last vs first
day) classifies the week (viral / normal / quiet) and sets how
many picks are allowed, and a hard gate empties the list in a
strongly falling week with no convincing candidate.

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

# Quiet-week steady-grower boost (v3): multiplier, drift window, and
# the slope / R^2 window a game must sit in to earn it. The drift
# window's lower edge matches the no-breakout gate's (-0.18) so the
# boost can never inflate a cover past the gate in a collapsing week.
QUIET_BOOST = 1.5
QUIET_BOOST_DRIFT_LO = -0.18
QUIET_BOOST_DRIFT_HI = 0.0
QUIET_BOOST_SLOPE_LO = 0.10
QUIET_BOOST_SLOPE_HI = 0.25
QUIET_BOOST_R2_MIN = 0.8

# Week-plan table: (max picks, cover threshold, launch slots) by week
# type. Viral weeks get the most room, quiet weeks the least, and
# quiet weeks take no launch picks at all.
WEEK_PLANS = {
    "viral": (10, 0.6, 3),
    "normal": (7, 0.6, 2),
    "quiet": (4, 0.6, 0),
}

# No-breakout gate: below this drift, an empty list beats weak picks
# unless some candidate's cover clears this bar.
GATE_DRIFT = -0.18
GATE_COVER = 2.5


def slope_bin(slope):
    """Index into SLOPE_BINS for a slope (edge bins catch the tails)."""
    if slope < -0.5:
        return 0
    if slope >= 0.5:
        return 7
    for k in range(8):
        if SLOPE_BINS[k] <= slope < SLOPE_BINS[k + 1]:
            return k
    return 7


def r2_band(r2):
    """Index into R2_BANDS for an R^2."""
    for k in range(3):
        if R2_BANDS[k] <= r2 < R2_BANDS[k + 1]:
            return k
    return 2


def retention_factor(fs, ss):
    """Weak-retention discount (v2, binary).

    fs / ss are the game's favorites rate and session length relative
    to the snapshot medians. A game players neither favorite (under
    70% of the median rate) nor stay in (under half the median
    session) rarely sustains a breakout, however fast it is growing
    right now: the plain quality factor only ever cut cover by ~20%
    for such games, so viral weeks kept ranking them above solid
    growers. Halving the factor demotes them. Smooth scalings of
    this cut were tried for v3 and all regressed (p09 0.91 -> 0.81),
    so the binary form stays.
    """
    if fs < 0.7 or ss < 0.5:
        return 0.5
    return 1.0


def quality_factor(fs, ss):
    """Quality factor from favorites rate and session length, with the
    weak-retention discount folded in."""
    q = clamp(fs, 0.7, 1.4) ** 0.4 * clamp(ss, 0.8, 1.3) ** 0.4
    return q * retention_factor(fs, ss)


def steady_grower_boost(slope, r2, dmed):
    """Quiet-week steady-grower boost (v3).

    In a mildly falling week the platform dip hides steady growers
    rather than killing them: a tight, moderate climb (R^2 >= 0.8,
    slope 0.10-0.25) is evidence the game compounds on its own, so
    its cover is multiplied by 1.5. The drift window stops at the
    no-breakout gate's edge (-0.18) so a boosted cover can never
    talk the gate out of emptying a collapsing week.
    """
    if QUIET_BOOST_DRIFT_LO < dmed <= QUIET_BOOST_DRIFT_HI:
        if r2 >= QUIET_BOOST_R2_MIN and QUIET_BOOST_SLOPE_LO <= slope < QUIET_BOOST_SLOPE_HI:
            return QUIET_BOOST
    return 1.0


def week_type(dmed):
    """Classify the week from platform drift: viral / normal / quiet."""
    if dmed > 0.25:
        return "viral"
    if dmed > 0.0:
        return "normal"
    return "quiet"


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


def score_game(g, visits, med_fs, med_ss, dmed):
    """Score one under-25k game: (cover, nonzero-day count, game id).

    Cover is the projected 30-day coverage of the gap to 100,000
    visits: current daily level x lookup multiplier x 30 days x
    quality factor, divided by the gap. Games with fewer than 5
    nonzero days are launches and score off their last day instead,
    quality-gated (full base only when both favorites and sessions
    beat the snapshot medians).
    """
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
    q = quality_factor(fs, ss)

    m = MED.get((slope_bin(slope), r2_band(r2)), BAND_MED[r2_band(r2)])
    if len(nz) >= 5:
        cover = level * m * 30.0 * q / gap if gap > 0 else 0.0
    else:
        last = daily[-1] if daily else 0
        base = last * 120.0 * q / gap if gap > 0 else 0.0
        cover = base if (fs > 1.0 and ss > 1.0) else base * 0.3

    cover *= steady_grower_boost(slope, r2, dmed)
    return (cover, len(nz), str(g.get("id")))


def select_picks(candidates, dmed):
    """Pick the ranked list from scored candidates for this week.

    Main candidates (5+ nonzero days) above the week's threshold,
    best cover first, up to the week's max picks; then launch picks
    fill the remaining slots up to the week's launch allowance.
    The no-breakout gate empties the list in a strongly falling
    week with no convincing candidate.
    """
    maxn, threshold, nlaunch = WEEK_PLANS[week_type(dmed)]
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
    if dmed < GATE_DRIFT:
        top = max((c[0] for c in candidates), default=None)
        if top is None or top < GATE_COVER:
            picks = []

    return picks[:10]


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
        candidates.append(score_game(g, visits, med_fs, med_ss, dmed))

    return {"ranked": select_picks(candidates, dmed)}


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
