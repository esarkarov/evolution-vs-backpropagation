# Traceability

Every number in [results.md](results.md) with the script that produces it and the saved file it is read from. Commands run from the project folder; the full command sequences are in [reproducing.md](../guides/reproducing.md). Values were read from the files named in the last column, not from the README.

## Seed ranges

The seed ranges of every part are listed once, in [methods.md](methods.md#seed-ranges). This file does not repeat them.

## Tuning

Script: `python -m experiments.tuning.run report` builds the summary from the log; the runs come from `python -m experiments.tuning.run 0`, `1`, `2`, `repro` and `freeze`.

| Claim in results.md | Value | Script | Source |
| --- | --- | --- | --- |
| Backpropagation winner, final selection | B06, 30/30, ERT 19.0 | `python -m experiments.tuning.run report` | [tuning_summary.csv](../../results/tuning/tuning_summary.csv) (row `bp,final,1`) |
| EA winner, final selection | E04, 30/30, ERT 4,115 (4,115.2) | `python -m experiments.tuning.run report` | [tuning_summary.csv](../../results/tuning/tuning_summary.csv) (row `ea,final,1`) |
| Log of every run | 666 rows | `python -m experiments.tuning.run 0` ... `freeze` | [tuning.csv](../../results/tuning/tuning.csv) |
| EA search covered 18 of 324 combinations; backprop grid covered fully | 18 of 324; 18 of 18 | not computed by a script; stated in the protocol | [protocols/tuning.md](../protocols/tuning.md) (Limitations) |
| Both winners at edges of their ranges; neither clearly better than its runner-up | text | not computed by a script; stated in the protocol | [protocols/tuning.md](../protocols/tuning.md) (Limitations) |

## Part B

| Claim in results.md | Value | Script | Source |
| --- | --- | --- | --- |
| Success rate, backpropagation | 30/30 | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt) |
| Success rate, EA | 30/30 | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt) |
| ERT, backpropagation (bootstrap 95%) | 17.2 (15.0 to 19.5) | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt), [part_b_summary.csv](../../results/part_b/part_b_summary.csv) |
| ERT, EA (bootstrap 95%) | 6,262.8 (3,398.4 to 10,696.1) | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt), [part_b_summary.csv](../../results/part_b/part_b_summary.csv) |
| Cost to target, median (interquartile range), backpropagation | 16.5 (12.0 to 21.0) | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt) |
| Cost to target, median (interquartile range), EA | 3,656.0 (1,962.0 to 5,574.0) | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt) |
| Backpropagation 364 times cheaper by ERT (bootstrap 95% 195-635) | 364.1 (195.1 to 634.9) | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt), [part_b_comparison.csv](../../results/part_b/part_b_comparison.csv) |
| Mann-Whitney p | 2.8e-11 (U = 0) | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt), [part_b_comparison.csv](../../results/part_b/part_b_comparison.csv) |
| A12 | 1.000 | `python -m experiments.part_b.stats` | [part_b_report.txt](../../results/part_b/part_b_report.txt), [part_b_comparison.csv](../../results/part_b/part_b_comparison.csv) |
| Test accuracy, median (200 test points), both methods | 0.995 (0.9950) | `python -m experiments.part_b.test_eval` | [part_b_test_report.txt](../../results/part_b/part_b_test_report.txt), [part_b_test_summary.csv](../../results/part_b/part_b_test_summary.csv) |
| Test accuracy, minimum, both methods | 0.985 (0.9850) | `python -m experiments.part_b.test_eval` | [part_b_test_report.txt](../../results/part_b/part_b_test_report.txt), [part_b_test_summary.csv](../../results/part_b/part_b_test_summary.csv) |
| Wall time per run, median, backpropagation | 16.2 ms (16.22 ms) | `python -m experiments.part_b.timing` | [part_b_timing_report.txt](../../results/part_b/part_b_timing_report.txt), [part_b_timing_summary.csv](../../results/part_b/part_b_timing_summary.csv) |
| Wall time per run, median, EA | 744 ms (744.25 ms) | `python -m experiments.part_b.timing` | [part_b_timing_report.txt](../../results/part_b/part_b_timing_report.txt), [part_b_timing_summary.csv](../../results/part_b/part_b_timing_summary.csv) |
| Only 1 of 10 timing rounds met the benchmark condition | 1 of 10 (round 7) | `python -m experiments.part_b.timing` | [part_b_timing.csv](../../results/part_b/part_b_timing.csv) (the count is recomputed from the benchmark rows: best 0.626 s, limit 0.751 s); the report states only that fewer than 5 rounds met the condition ([part_b_timing_report.txt](../../results/part_b/part_b_timing_report.txt)) |
| Test set evaluated once, on 30 kept networks per method | 30 per method | `python -m experiments.part_b.test_eval` | [part_b_test_report.txt](../../results/part_b/part_b_test_report.txt) |

## Part C

All rows: `python -m experiments.part_c.run main` makes the runs, `python -m experiments.part_c.stats` the report.

| Claim in results.md | Value | Script | Source |
| --- | --- | --- | --- |
| Backpropagation, single run: success rate (exact 95%) | 3/30 (0.021-0.265) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt), [part_c_summary.csv](../../results/part_c/part_c_summary.csv) |
| Backpropagation, single run: ERT (bootstrap 95%) | 306,708.0 (117,786.4 to not reached) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| EA, population 30: success rate | 6/30 (0.077-0.386) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| EA, population 30: ERT | 544,530.7 (255,548.7 to 1,894,874.0) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| EA, population 200: success rate | 7/30 (0.099-0.423) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| EA, population 200: ERT | 503,041.7 (244,238.0 to 1,357,046.0) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| EA, population 1000: success rate | 20/30 (0.472-0.827) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| EA, population 1000: ERT | 162,277.8 (117,646.6 to 240,255.9) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| Restarts, all 10 run (primary): success rate | 28/30 (0.779-0.992) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| Restarts, all 10 run (primary): ERT | 306,529.0 (272,893.4 to 354,802.1) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| Restarts, stop at first success (secondary): success rate | 28/30 (0.779-0.992) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| Restarts, stop at first success (secondary): ERT | 127,399.1 (79,212.6 to 186,483.5) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| ERT ratio, population 1000 over all-10 restarts | 0.53 (0.37 to 0.81) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt), [part_c_comparison.csv](../../results/part_c/part_c_comparison.csv) |
| ERT ratio, population 1000 over restarts that stop at first success | 1.27 (0.76 to 2.39) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt), [part_c_comparison.csv](../../results/part_c/part_c_comparison.csv) |
| ERT ratio, population 200 over all-10 restarts | 1.64 (0.81 to 4.67) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt), [part_c_comparison.csv](../../results/part_c/part_c_comparison.csv) |
| H1 held | single-run backpropagation 3/30 | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| H2 held | EA population 30 6/30 against 3/30 | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| H3 not held | ERT 544,531 to 503,042 to 162,278 (raw 544,530.7; 503,041.7; 162,277.8) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| H4 held | restarts 28/30 against 3/30 | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| H5 not held | population 1000 ERT 162,278 against restarts 306,529 (raw 162,277.8; 306,529.0) | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) |
| H6 not held (39.4 degrees apart; barrier on all 24 lines) | 39.4 degrees; 24 of 24 lines | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt), [part_c_stuck_lines.csv](../../results/part_c/part_c_stuck_lines.csv) |
| Stuck run: backpropagation seed 0, 27 failed seeds | seed 0, 27 failed | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt) |
| Kept validation accuracy | 0.905 | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt) |
| Training loss | 0.357 (0.356777) | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt), [part_c_stuck_summary.csv](../../results/part_c/part_c_stuck_summary.csv) |
| Gradient norm | 0.032 (3.201e-02) | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt) |
| Both hidden units saturated (97-98% of points with abs(a) > 0.95) | 0.977 and 0.967 | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt) (values are shares; the 97-98% is their rounding) |
| 3 negative Hessian eigenvalues | 3 | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt), [part_c_stuck_hessian.csv](../../results/part_c/part_c_stuck_hessian.csv) |
| Loss barrier on all 24 straight lines to solved seeds 13, 17, 20 | 0 of 8 lines without a barrier, for each of the 3 seeds | `python -m experiments.part_c.stuck_run` | [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt), [part_c_stuck_lines.csv](../../results/part_c/part_c_stuck_lines.csv) |
| Population 200 and 1000 ended on the budget in 20 and 9 of 30 runs | 20; 9 | `python -m experiments.part_c.stats` | [part_c_report.txt](../../results/part_c/part_c_report.txt) (stops, `budget`) |

## Part D

Runs: `python -m experiments.part_d.run main`. Statistics: `python -m experiments.part_d.stats`.

| Claim in results.md | Value | Script | Source |
| --- | --- | --- | --- |
| Backpropagation, step, true derivative: success rate | 0/20 (0.00-0.17); ERT not defined | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt), [part_d_summary.csv](../../results/part_d/part_d_summary.csv) |
| Same row: validation accuracy median / min | 0.827 / 0.670 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Same row: test accuracy median / min | 0.875 / 0.745 | `python -m experiments.part_d.test_eval` | [part_d_test_report.txt](../../results/part_d/part_d_test_report.txt), [part_d_test_summary.csv](../../results/part_d/part_d_test_summary.csv) |
| EA, step: success rate | 13/20 (0.41-0.85) | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| EA, step: ERT | 32,149.2 (12,951.5 to 71,401.3) | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| EA, step: validation accuracy median / min | 0.990 / 0.895 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| EA, step: test accuracy median / min | 0.995 / 0.915 | `python -m experiments.part_d.test_eval` | [part_d_test_report.txt](../../results/part_d/part_d_test_report.txt) |
| Frozen control (diagnostic): success rate | 0/20 (0.00-0.17) | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Frozen control: validation median / min | 0.923 / 0.885 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Frozen control: test median / min | 0.955 / 0.910 | `python -m experiments.part_d.test_eval` | [part_d_test_report.txt](../../results/part_d/part_d_test_report.txt) |
| Straight-through (bonus): success rate | 0/20 (0.00-0.17) | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Straight-through: validation median / min | 0.865 / 0.855 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Straight-through: test median / min | 0.888 / 0.875 (raw 0.8875 / 0.8750) | `python -m experiments.part_d.test_eval` | [part_d_test_report.txt](../../results/part_d/part_d_test_report.txt) (0.8875 and 0.8750) |
| Reference, Part B backpropagation (tanh): success, ERT | 20/20 (0.83-1.00); 17.4 (14.4 to 20.6) | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Reference, Part B backpropagation: validation median / min | 0.995 / 0.990 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Reference, Part B EA (tanh): success, ERT | 20/20 (0.83-1.00); 3,694 (3,693.8; 2,996.6 to 4,447.0) | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Reference, Part B EA: validation median / min | 0.990 / 0.990 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Reference rows, test accuracy median / min (both methods) | 0.995 / 0.985 | `python -m experiments.part_d.test_reference` | [part_d_test_reference.txt](../../results/part_d/part_d_test_reference.txt) |
| Movement, step backpropagation: Wih, bh, Who, bo | 0 (0/20), 0 (0/20), 7.88 (20/20), 1.91 (20/20) (raw medians 7.8766 and 1.9060) | `python -m experiments.part_d.movement` | [part_d_report.txt](../../results/part_d/part_d_report.txt), [part_d_movement_summary.csv](../../results/part_d/part_d_movement_summary.csv) |
| Movement, step EA (proxy): Wih, bh, Who, bo | 3.20, 2.31, 4.16, 1.02 (all 20/20) (raw medians 3.2029, 2.3094, 4.1594, 1.0177) | `python -m experiments.part_d.movement` | [part_d_report.txt](../../results/part_d/part_d_report.txt), [part_d_movement_summary.csv](../../results/part_d/part_d_movement_summary.csv) |
| Movement, frozen control: Wih, bh, Who, bo | 0 (0/20), 0 (0/20), 170.9 (20/20), 2.00 (20/20) | `python -m experiments.part_d.movement` | [part_d_report.txt](../../results/part_d/part_d_report.txt), [part_d_movement_summary.csv](../../results/part_d/part_d_movement_summary.csv) |
| Movement, straight-through: Wih, bh, Who, bo | 97.2, 6.27, 6.72, 1.53 (all 20/20) (raw medians 97.2412, 6.2666, 6.7155, 1.5342) | `python -m experiments.part_d.movement` | [part_d_report.txt](../../results/part_d/part_d_report.txt), [part_d_movement_summary.csv](../../results/part_d/part_d_movement_summary.csv) |
| Finite differences in Wih and bh are 0 (0 of 12 parameters nonzero, seeds 0-4) | 0 of 12, seeds 0-4 | `python -m experiments.part_d.checks` | [part_d_checks.txt](../../results/part_d/part_d_checks.txt) |
| Threshold crossing: difference 1.9e2, 1.9e4, 1.9e6 for steps 1e-3, 1e-5, 1e-7 | 1.932e+02, 1.932e+04, 1.932e+06 | `python -m experiments.part_d.checks` | [part_d_checks.txt](../../results/part_d/part_d_checks.txt) |
| Output-layer check largest difference | 2.4e-10 (2.44e-10) | `python -m experiments.part_d.checks` | [part_d_checks.txt](../../results/part_d/part_d_checks.txt) |
| D-H1 held | 0/20 against 20/20 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| D-H2 held | 0.923 against 0.827 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| D-H3 held | 20/20 in every group; 0.990 against 0.827 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| D-H4 (bonus) held | 20/20; 0.865 against 0.827 | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Verified properties (Wih and bh exactly unchanged; Who and bo changed in all 20 seeds) | verified | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) (P1 and P2) |
| Straight-through learning rate: tuned over 0.03, 0.1, 0.3; chose 0.3 | 0.3 | `python -m experiments.part_d.ste_tuning` | [part_d_ste_tuning_report.txt](../../results/part_d/ste_tuning/part_d_ste_tuning_report.txt), [part_d_ste_tuning_summary.csv](../../results/part_d/ste_tuning/part_d_ste_tuning_summary.csv) |
| Default and tuned runs identical, counted as one set | identical in all 20 seeds | `python -m experiments.part_d.stats` | [part_d_report.txt](../../results/part_d/part_d_report.txt) |
| Test set evaluated once, on the 20 kept networks per method | 20 per method | `python -m experiments.part_d.test_eval` | [part_d_test_report.txt](../../results/part_d/part_d_test_report.txt) |

## Figures

| Figure | Script | File |
| --- | --- | --- |
| Part B ECDF, secondary ECDF, decision boundaries | `python -m experiments.part_b.figures` | [part_b_ecdf](../../figures/part_b/part_b_ecdf.png), [part_b_ecdf_secondary](../../figures/part_b/part_b_ecdf_secondary.png), [part_b_boundaries](../../figures/part_b/part_b_boundaries.png) |
| Part C ECDF and stuck-run figures | `python -m experiments.part_c.figures` | [part_c_ecdf](../../figures/part_c/part_c_ecdf.png), [part_c_stuck_boundary](../../figures/part_c/part_c_stuck_boundary.png), [part_c_stuck_curve](../../figures/part_c/part_c_stuck_curve.png), [part_c_stuck_line](../../figures/part_c/part_c_stuck_line.png) |
| Part D ECDF, decision boundaries, movement | `python -m experiments.part_d.figures` | [part_d_ecdf](../../figures/part_d/part_d_ecdf.png), [part_d_boundaries](../../figures/part_d/part_d_boundaries.png), [part_d_movement](../../figures/part_d/part_d_movement.png) |

## Numbers in results.md that could not be traced to a file

- "about 757 or 150 generations" (Part C limitations): not in any result file. It is stated in the protocol, [protocols/part_c.md](../protocols/part_c.md) ("Setup", about 150 generations at population 1000; addendum 2026-12-07 for "about 757 or 150"), as budget arithmetic. The report gives the median generations at the stop, 756 for population 200 and 97 for population 1000, in [part_c_report.txt](../../results/part_c/part_c_report.txt).
- "97-98% of points" (Part C stuck run): the report gives the shares 0.977 and 0.967 for the two hidden units; the range is their rounding.
- The tuning limitations "18 of 324 combinations" and "18 of 18" come from the protocol text, not from a script or result file.
