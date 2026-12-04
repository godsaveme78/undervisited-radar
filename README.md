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
quality factor from favorites rate and session length. The platform drift
of big games classifies the week (viral / normal / quiet) and sets how many
picks are allowed; a strongly falling week with no convincing candidate
returns an empty list.

## Changelog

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
