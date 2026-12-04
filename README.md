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
