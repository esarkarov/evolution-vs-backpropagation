# Decisions

A short, dated log of design and protocol decisions. Each entry gives the decision, the reason as the repository records it, and where it is recorded. Dates are those of the protocol text or addendum. Where the repository records no reason, the entry says so.

## 2026-12-03 Tuning

- **B06 and E04 were selected.** Both won the rule fixed before the runs: the lowest ERT on the final seeds 110-139, with ERT alone deciding and no success-rate threshold. The protocol was written before the first tuning run. Recorded in [protocols/tuning.md](../protocols/tuning.md) ("How the winner is chosen" and the addendum "decision and freeze"); numbers in [results.md](results.md#tuning-results).
- **Tuning limitations were stated, not removed.** Both winners sit at edges of their search ranges, the EA search covered 18 of 324 combinations, and the intervals of each winner overlap those of its runner-up; the group decided not to extend the search. Recorded in [protocols/tuning.md](../protocols/tuning.md) (addendum, "Limitations").

## 2026-12-04 Part B

- **Wall time is secondary, with a fallback.** If fewer than 5 timing rounds meet the benchmark condition, the 5 completed rounds with the lowest slower benchmark are used and the report says the condition was not met. This happened, and results.md carries the warning. Rule in [protocols/part_b.md](../protocols/part_b.md) ("Wall-clock time (secondary)"); outcome in [part_b_timing_report.txt](../../results/part_b/part_b_timing_report.txt). The protocol records the rule; it does not record why a fallback was needed.
- **The test set is used once.** `test_eval.py` runs only after everything else is committed and the owner approves, and refuses to run if its output exists. Recorded in [protocols/part_b.md](../protocols/part_b.md) ("Test set").
- **Scripts run without Git and never overwrite results.** The assignment asks for scripts that run as delivered from a zip, so the frozen files are checked by SHA-256 hash when Git is absent. The change altered no setting, seed, statistic or result. Recorded in [protocols/part_b.md](../protocols/part_b.md) (addendum 2026-12-04).

## 2026-12-07 Part C

- **Settings were not retuned for the 2-2-2 network.** Part C uses the Part B settings, tuned on the 2-4-2 network. The protocol states this as the setup; results.md lists "settings come from 2-4-2" as a limitation. No further reason is recorded. [protocols/part_c.md](../protocols/part_c.md) ("Setup", "Limitations").
- **The stuck run is chosen by a rule fixed in advance.** Among the failed backpropagation runs on seeds 0-29, the one at the lower median kept validation accuracy (ties: lowest seed), so the run was not picked by hand. Recorded in [protocols/part_c.md](../protocols/part_c.md) ("Stuck-run analysis"); result in [part_c_stuck_report.txt](../../results/part_c/part_c_stuck_report.txt).
- **Budget and patience stay 150,000 and 30,000 for all EA population sizes, and all run histories are saved in full.** The pilot did not trigger the population-1000 check, and the projected size of the saved runs was 22 MB, under the 50 MB limit. Recorded in [protocols/part_c.md](../protocols/part_c.md) (addendum 2026-12-07).

## 2026-12-08 Part D

- **Step copies of the two project files are the one exception to "never change forward".** The owner confirmed it; the originals stay byte-identical, and `CLAUDE.md` records the exception. Recorded in [protocols/part_d.md](../protocols/part_d.md) (addendum "pilot outcome and project rule").
- **Settings were not retuned for step networks.** Part D uses the Part B settings, tuned on tanh 2-4-2. The comparison therefore measures these settings, not each method's best case. Recorded in [protocols/part_d.md](../protocols/part_d.md) ("Limitations"); no further reason is recorded.
- **Only the straight-through learning rate was tuned.** It was tuned over 0.03, 0.1 and 0.3 on seeds 100-109, at the owner's request, with a rule fixed in advance (highest median best validation accuracy, ties to the lower rate). It chose 0.3, the default, so the default and tuned runs are identical and count as one set; the row stays labelled bonus. Recorded in [protocols/part_d.md](../protocols/part_d.md) (addenda "straight-through learning-rate tuning" and "after the official runs"); numbers in [part_d_ste_tuning_report.txt](../../results/part_d/ste_tuning/part_d_ste_tuning_report.txt).
- **The test set is used once per part.** For Part D it was used on the 20 kept networks per method, after all results were committed and with the owner's approval; the tanh reference rows quote Part B's saved test accuracies and were not evaluated again. Recorded in [protocols/part_d.md](../protocols/part_d.md) ("Test-set rule").

## 2026-12-08 Restructure

- **The repository was restructured after the results were final.** Scripts moved into `experiments/<part>/`, results and figures into per-part folders, and protocols into `docs/protocols/`. Every move is a `git mv`; the contents of moved results and figures are unchanged, and no setting, seed, rule or result changed. Recorded in [archive/migration_map.md](../archive/migration_map.md) and in the "files moved" addendum of each protocol.
- **Verification of the restructure, as recorded in the repository:** a rebuild from the saved runs differs from the saved reports only in the recorded commit hash, and figure PDFs differ only in their creation date ([archive/migration_map.md](../archive/migration_map.md), Notes). Generated reports keep their original path texts on purpose so that rebuilt reports stay identical.
- **The documentation was restructured a second time.** README became a front page and its detail moved to `docs/`. Only paths changed. Recorded in [archive/migration_map.md](../archive/migration_map.md) (second section) and in the addendum of each protocol.

## 2026-12-09 Layout tidy

- **`app/` and `docs/` were reorganised and the documentation shortened; requirements were merged into one file.** Only paths, imports and prose changed; no number, result or protocol text changed. Recorded in [archive/migration_map.md](../archive/migration_map.md) (third section).
