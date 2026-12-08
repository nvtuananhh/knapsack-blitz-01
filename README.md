# 0/1 Knapsack Blitz: Fastest Solver Wins

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/nguyen-anh/knapsack-blitz-01/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/nguyen-anh/knapsack-blitz-01/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact, CPU-time optimised 0/1 knapsack solver in pure Python 3.13
(standard library only, no network). The grader mounts one test file,
`/input/<id>.in`; the solver reads it and writes one maximum total
value per case to `/output/<id>.out` (standard input is closed and
standard output is not read). The directories come from
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` when the sandbox sets
them, falling back to `/input` and `/output`.

## Usage

```sh
# The grader mounts the test at /input/<id>.in and reads /output/<id>.out.
# To try it locally with the same layout:
mkdir -p /input /output
cp mycase.in /input/
python3 main.py
cat /output/mycase.out
```

Input format:

```
T
N W
w1 v1
...
wN vN
```

One integer per line in `/output/<id>.out`: the exact optimal value for each case.

## How it wins on speed

The score is exactness first (a wrong answer fails) and CPU time second,
so the solver adapts per case instead of running one algorithm for all:

- **Structural special cases** — all weights equal (greedy by value),
  all values equal (greedy by weight), value proportional to weight
  (subset-sum via C-speed bigint bitset).
- **Branch-and-bound first** — fractional-knapsack bound in exact integer
  arithmetic, density order, greedy incumbent, 1M-node budget. Measured
  100–5000x faster than dense DP on random instances in every regime
  (0.3 ms vs 740 ms at N=200, W=50k; 0.9 ms vs 4.3 s at N=500, W=100k).
- **Guaranteed fallbacks** when the B&B budget is exhausted
  (adversarial correlated instances): dense DP by weight or by value
  (list-comprehension inner loop, ~80 ns/element), meet-in-the-middle
  for N ≤ 40, sparse Pareto-frontier DP last.

Verified exact on 298/298 generated cases (brute force up to N=15,
cross-checked DP / frontier / MITM / B&B on medium cases, plus naive-DP
spot checks) across random, w=v, small-weight, equal-weight, tiny-value,
proportional and strongly-correlated families.
