# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, 15 paid places). Given one snapshot of Roblox games, rank up to 10
games under 25,000 visits most likely to reach 100,000 visits within 30 days.

## How it works

For each eligible game, an OLS line is fitted to `log(daily_visits + 1)`
over its nonzero days. The slope only means growth when the fit is tight:
a steep slope with low R² is a collapsing game, while a moderate slope with
R² ≥ 0.8 keeps compounding. A lookup table (median future-daily / level,
fitted on the 12 training snapshots) turns the (slope bin, R² band) into a
projected 30-day coverage of the gap to 100,000 visits, adjusted by a
quality factor from favorites rate and session length. Two corrections
shape that factor: the weak-retention discount halves it for games
players neither favorite nor stay in (v2), and the quiet-week
steady-grower boost multiplies cover by 1.5 for tight, moderate
climbers (R² ≥ 0.8, slope 0.10–0.25) in a mildly falling week (v3).
The platform drift
of big games classifies the week (viral / normal / quiet) and sets how many
picks are allowed; a strongly falling week with no convincing candidate
returns an empty list.

## Changelog

### v3 — quiet-week steady-grower boost + scoring restructure (5 Dec 2026)

- **What changed:** `main.py` was restructured around per-game scoring
  (`score_game`) and pick selection (`select_picks`), with the quality
  factor, the weak-retention discount, and the week plan each extracted
  into named helpers (`quality_factor`, `retention_factor`,
  `steady_grower_boost`, `week_type`) instead of inline code. The only
  behavior change is the new boost: in a mildly falling week
  (-0.18 < drift ≤ 0) a game with a tight, moderate climb (R² ≥ 0.8,
  slope 0.10–0.25) gets its cover multiplied by 1.5. The lookup tables
  are unchanged.
- **Why:** quiet week p04 was the only dev case below 0.6 (0.5531): it
  missed breakout g18291 (slope 0.110, R² 0.86, cover 0.43, just under
  the 0.6 threshold) and g63740 (cover 0.33). A steady grower in a
  mildly falling week is hidden by the platform dip, not killed by it,
  so the targeted boost lifts g18291 to 0.65 and into the list. The
  boost is fenced off from collapsing weeks (drift ≤ -0.18) on purpose:
  unguarded, 1.5x already breaks the no-breakout gate in p11, and 2.0x
  breaks p10 too. 1.5x and 1.75x score identically; 1.5x was chosen as
  the more conservative value, and the result is insensitive to the
  exact slope/R² window edges.
- **Grade (reference checker, dev cases):** still 13/13 pass at bar 0.4,
  now **12/12 at bar 0.6** (was 11/12). Mean DCG 0.7838 → **0.7950**
  over all 13 cases (0.7658 → **0.7780** over p01–p12): p04
  0.5531 → **0.6992**; every other case byte-identical, including ex1
  and the three no-breakout weeks (empty lists). Leave-one-week-out CV
  (tables refit without the held week) also improves: 12/12 at 0.4,
  **12/12 at 0.6** (was 11/12), mean DCG 0.7385 → **0.7507**, with
  p04 0.553 → 0.699 and no week regressing. Two runs are byte-identical;
  all 13 cases grade in ~0.1 s total.
- **Rejected during tuning (kept out of v3):** graded (smooth) retention
  discounts instead of the binary v2 cut — all regress, worst p09
  0.91 → 0.81–0.82, so the binary cut stays; launch picks in quiet
  weeks, re-tested with the boost — still demotes p01/p02 to 0.47;
  lowering the quiet-week threshold to 0.5 — p02 0.61 → 0.47 and p03
  0.77 → 0.64; raising quiet-week max picks to 5–6 — no effect, no
  further candidate clears the threshold.

### v2 — weak-retention discount (5 Dec 2026)

- **What changed:** the quality factor `q` is now halved for any game
  whose favorites rate is under 70% of the snapshot median **or** whose
  average session is under half the median. The old `q` clamps only ever
  cut cover by ~20% for such games, so viral weeks kept ranking them
  above solid growers; the discount demotes them instead.
- **Why:** in the dev weeks, the top misses in viral weeks were exactly
  these games — e.g. p09's g90457 (favorites 0.14x median, sessions
  0.24x) and p08's g1002 (0.44x / 0.26x) ranked in the top 10 while
  true breakouts sat just below the cut.
- **Grade (reference checker, dev cases):** still 13/13 pass at bar 0.4,
  11/12 at bar 0.6 (only quiet week p04 at 0.5531, unchanged). Mean DCG
  0.7694 → **0.7838** over all 13 cases (0.7501 → 0.7658 over p01–p12):
  p07 0.6353 → 0.6442, p08 0.7885 → 0.8007, p09 0.7382 → **0.9052**; all
  other cases unchanged, including ex1 and the three no-breakout weeks
  (empty lists). Leave-one-week-out CV (tables refit without the held
  week) also improves: 12/12 at 0.4, 11/12 at 0.6, mean DCG
  0.7299 → **0.7385**, with no week regressing.
- **Rejected during tuning (kept out of v2):** lowering the quiet-week
  cover threshold (lifts p04 in-sample but drops p01/p02 below the 0.4
  bar); allowing launch picks in quiet weeks (top-cover launches there
  are one-day spikes and mostly miss); shrinking the small lookup cells
  toward their band medians (no gain, LO-WO regresses at k≥3); blending
  in the recent 5-day slope in viral weeks (lifts p07 a lot but is
  unstable week to week: p08 LO-WO falls to 0.649); capping the
  aggressive (slope-bin 7, R²-band 2) lookup cell (no effect on picks).

## Run locally

```sh
python3 main.py <input-dir> <output-dir>
```

Every `*.in` file in the input directory produces a `<id>.out` file with
`{"ranked": [...]}` in the output directory. With no arguments it reads
`/input` and writes `/output`, as the grader does.

## Verify

```sh
node kit/examples/reference/checker/pack/main.ts <input> <reference> <answer>
```

Python 3.13 standard library only. No network, no randomness, deterministic.
