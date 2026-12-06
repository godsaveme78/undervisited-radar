"""Undervisited Roblox Radar v4.

Reads one snapshot of Roblox game records and writes a ranked shortlist of
the eligible games (under 25,000 visits) most likely to pass 100,000 visits
within the next 30 days.

Method (two tracks, both built on a capped, slowly-decaying exponential
projection of the mean of the last 3 daily counts):

1. Steady track: every eligible game gets a projection probability that its
   visits + 30 days of growth reach 100,000, multiplied by a mild quality
   factor (log-fit R-squared, favorites share, session length, spike
   discount) and a strong quality gate that rewards smooth, persistent
   growth: (0.2 + 0.8*R^2^3) * (0.2 + 0.8*up-fraction^3).
2. Launch track: young games (released at most 10 days ago) whose 10-day
   log-slope is steep are scored separately. Their growth rate is measured
   over their active days only (slope and log-slope of the last 3 days),
   because the 10-day slope of a launch is inflated by the zeros before
   release and its plain up-fraction is structurally low. A launch only
   counts when it has at least 3 active days and a recent level of at
   least 200 visits a day, and only when its score clears a per-kind
   threshold.

The kind of week is inferred from the whole platform: the median over all
games of log((mean of last 3 days + 1) / (mean of first 3 days + 1)).
A strongly negative drift means nothing broke out, so the answer is empty.
List sizes follow the kind: quiet 1 steady + 1 launch, normal 4 steady +
1 launch, viral 7 steady + 3 launches. In a normal week a launch slot
whose score is below threshold is left empty on purpose: a fifth pick
only grows the score's denominator when the week holds four breakouts.
In quiet and viral weeks the empty slots are filled with the next steady
games instead (in a quiet week the second steady game is a real
candidate; in a viral week the denominator is already maxed out).

Usage: python3 main.py [input_dir] [output_dir]
Input/output directories may also come from the MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR environment variables; the defaults are /input /output.
Each <id>.in in the input directory produces an <id>.out with JSON
{"ranked": [...]}. The program is deterministic and uses only the
standard library.
"""

import json
import math
import os
import sys

# --- tuned constants -------------------------------------------------------
PROJ_CAP = 0.15        # cap on the steady daily log-growth rate
PROJ_DECAY = 0.97      # per-day decay of the growth rate
PROJ_SPREAD = 0.45     # logistic spread as a fraction of the projection
GATE_BASE = 0.2        # base of the strong quality gate
GATE_EXP = 3           # exponent of the strong quality gate
LAUNCH_CAP = 0.10      # cap on the launch daily growth rate
LAUNCH_MIN_LEVEL = 200.0   # a launch needs this recent daily level
LAUNCH_MIN_ACTIVE = 3      # ... and this many active days
LAUNCH_MAX_AGE = 10        # ... and to be at most this many days old
LAUNCH_MIN_SLOPE = 0.4     # ... and a steep 10-day log-slope
THRESHOLDS = {"quiet": 0.02, "normal": 0.35, "viral": 0.08}
SLOTS = {"quiet": (1, 1), "normal": (4, 1), "viral": (7, 3), "none": (0, 0)}
FILL_STEADY = {"quiet": True, "normal": False, "viral": True, "none": False}


def _log_slope(values):
    """Slope and R-squared of a least-squares fit of log(x + 1) on time."""
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    ys = [math.log(v + 1.0) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = 0.0
    sxy = 0.0
    syy = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        dy = y - my
        sxx += dx * dx
        sxy += dx * dy
        syy += dy * dy
    if sxx <= 0.0:
        return 0.0, 0.0
    slope = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0.0 else 0.0
    if r2 < 0.0:
        r2 = 0.0
    elif r2 > 1.0:
        r2 = 1.0
    return slope, r2


def _up_fraction(values):
    """Share of day-to-day steps where the count rose."""
    n = len(values)
    if n < 2:
        return 0.0
    ups = 0
    for i in range(n - 1):
        if values[i + 1] > values[i]:
            ups += 1
    return ups / (n - 1)


def game_features(game):
    """Per-game features used by both tracks. Missing keys are tolerated."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    visits = game.get("visits") or 0
    if visits < 0:
        visits = 0
    last3 = daily[-3:] if n else []
    m3 = (sum(last3) / len(last3)) if last3 else 0.0
    m14 = (sum(daily) / n) if n else 0.0
    spike = (max(daily) / m14) if m14 > 0.0 else 1.0
    slope, r2 = _log_slope(daily[-10:])
    up = _up_fraction(daily)
    # Active days: from the first nonzero count onward.
    first = n
    for i, v in enumerate(daily):
        if v > 0:
            first = i
            break
    active = daily[first:]
    nact = len(active)
    up_act = _up_fraction(active)
    slope_nz, r2_nz = _log_slope(active)
    sl3, _ = _log_slope(daily[-3:])
    fav = 0.0
    if visits > 0:
        fav = (game.get("favorites") or 0) / visits
    sess = game.get("avg_session_min") or 0.0
    age = game.get("days_since_release") or 1
    if age < 1:
        age = 1
    return {
        "id": game.get("id"),
        "visits": visits,
        "m3": m3,
        "slope": slope,
        "r2": r2,
        "up": up,
        "spike": spike,
        "fav": fav,
        "sess": sess,
        "age": age,
        "nact": nact,
        "up_act": up_act,
        "slope_nz": slope_nz,
        "r2_nz": r2_nz,
        "sl3": sl3,
    }


def _project_probability(m3, visits, rate, decay=PROJ_DECAY,
                         spread_frac=PROJ_SPREAD):
    """Probability that visits + 30 days of decaying exponential growth
    reach 100,000, under a logistic with a spread that grows with the
    projection itself."""
    future = 0.0
    level = m3
    for t in range(30):
        level *= 1.0 + rate * (decay ** t)
        if level < 0.0:
            level = 0.0
        future += level
    proj = visits + future
    spread = spread_frac * proj + 8000.0
    z = (proj - 100000.0) / spread
    if z >= 60.0:
        return 1.0
    if z <= -60.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _quality(f, use_r2):
    """Mild quality factor from favorites share, session length and a
    discount for one-day spikes."""
    q = 0.85 + 0.3 * min(f["fav"] / 0.08, 1.0)
    q *= 0.85 + 0.3 * min(f["sess"] / 10.0, 1.0)
    if f["spike"] > 3.5:
        q *= math.sqrt(3.5 / f["spike"])
    if use_r2:
        q *= 0.7 + 0.3 * f["r2"]
    return q


def steady_score(f):
    """Score for the steady-grower track."""
    rate = f["slope"]
    if rate > PROJ_CAP:
        rate = PROJ_CAP
    elif rate < -0.10:
        rate = -0.10
    prob = _project_probability(f["m3"], f["visits"], rate)
    q = _quality(f, use_r2=True)
    gate = (GATE_BASE + (1.0 - GATE_BASE) * f["r2"] ** GATE_EXP)
    gate *= (GATE_BASE + (1.0 - GATE_BASE) * f["up"] ** GATE_EXP)
    return prob * q * gate


def launch_score(f):
    """Score for the launch track, or None when the game is not a
    credible launch candidate."""
    if f["age"] > LAUNCH_MAX_AGE:
        return None
    if f["slope"] < LAUNCH_MIN_SLOPE:
        return None
    if f["nact"] < LAUNCH_MIN_ACTIVE:
        return None
    if f["m3"] < LAUNCH_MIN_LEVEL:
        return None
    rate = 0.5 * f["slope_nz"] + 0.5 * f["sl3"]
    if rate > LAUNCH_CAP:
        rate = LAUNCH_CAP
    elif rate < -0.10:
        rate = -0.10
    prob = _project_probability(f["m3"], f["visits"], rate)
    q = _quality(f, use_r2=False)
    gate = (0.1 + 0.9 * f["r2_nz"] ** 3) * (0.1 + 0.9 * f["up_act"] ** 3)
    return prob * q * gate


def week_kind(games):
    """Classify the week from the platform-wide drift: the median over all
    games of log((mean of the last 3 days + 1) / (mean of the first 3 days
    + 1)). Strongly negative drift means no breakout week."""
    drifts = []
    for g in games:
        daily = g.get("daily_visits") or []
        if len(daily) >= 6:
            first = sum(daily[:3]) / 3.0
            last = sum(daily[-3:]) / 3.0
            drifts.append(math.log((last + 1.0) / (first + 1.0)))
        elif len(daily) >= 2:
            drifts.append(math.log((daily[-1] + 1.0) / (daily[0] + 1.0)))
    if not drifts:
        return "quiet"
    drifts.sort()
    m = len(drifts)
    drift = drifts[m // 2] if m % 2 else 0.5 * (drifts[m // 2 - 1] + drifts[m // 2])
    if drift < -0.10:
        return "none"
    if drift > 0.25:
        return "viral"
    if drift > 0.03:
        return "normal"
    return "quiet"


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    kind = week_kind(games)
    n_steady, n_launch = SLOTS[kind]
    if n_steady == 0 and n_launch == 0:
        return []
    feats = []
    for g in games:
        if (g.get("visits") or 0) < 25000:
            feats.append(game_features(g))
    steady = sorted(feats, key=lambda f: (-steady_score(f), f["id"]))
    launches = []
    for f in feats:
        s = launch_score(f)
        if s is not None and s >= THRESHOLDS[kind]:
            launches.append((s, f))
    launches.sort(key=lambda t: (-t[0], t[1]["id"]))
    picks = []
    for f in steady:
        if len(picks) >= n_steady:
            break
        picks.append(f["id"])
    for _, f in launches:
        if len(picks) >= n_steady + n_launch:
            break
        if f["id"] not in picks:
            picks.append(f["id"])
    if FILL_STEADY[kind]:
        for f in steady:
            if len(picks) >= n_steady + n_launch:
                break
            if f["id"] not in picks:
                picks.append(f["id"])
    return picks[:10]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    in_arg = argv[1] if len(argv) > 1 else os.environ.get(
        "MAKEFUN_INPUT_DIR", "/input")
    out_arg = argv[2] if len(argv) > 2 else os.environ.get(
        "MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isfile(in_arg):
        out_path = out_arg
        if os.path.isdir(out_arg):
            base = os.path.basename(in_arg)
            stem = base[:-3] if base.endswith(".in") else base
            out_path = os.path.join(out_arg, stem + ".out")
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        process_file(in_arg, out_path)
        return 0
    os.makedirs(out_arg, exist_ok=True)
    for name in sorted(os.listdir(in_arg)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_arg, name),
                     os.path.join(out_arg, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
