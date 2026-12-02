# Nonogram Solver

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/r/6yqrkbx0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Node](https://img.shields.io/badge/Node-22-green)](https://nodejs.org)

A fast, deterministic nonogram (picture-logic puzzle) solver written in TypeScript for the make.fun `nonogram-solver-01` bounty.

## Approach

- **Exact DP line solver** — each row and column is solved exactly against its clues with dynamic programming, propagating forced cells until fixpoint.
- **Belief propagation** — row/column factors exchange cavity-corrected messages (damped at 0.5) to estimate per-cell marginals across the whole grid.
- **BP-guided decimation** — cells whose belief is ≥ 0.998 or ≤ 0.002 and stable across two consecutive BP runs are batch-fixed, then propagation resumes.
- **Tail phase** — probing with conflict-directed unfixing, falling back to placement-branching depth-first search for the last hard cells.
- **Work budget** — a fixed count of line solves (never wall-clock), so the solver is fully deterministic: identical input always yields identical output.

## Results

- Practice set: **900,000 / 1,000,000** (9 of 10 instances perfect) in ~9 s
- Fresh held-out sets: 900,000 and 1,000,000
- Determinism verified: two runs byte-identical

## Usage

```bash
node main.ts < input.json > output.json
```

Reads the instance set on stdin, writes one solved grid per instance to stdout.

## Links

- Bounty: https://make.fun — join with my referral: https://make.fun/r/6yqrkbx0
- License: MIT
