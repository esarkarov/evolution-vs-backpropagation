# Migration map

Generated from the Git history between the tag `before-restructure` and the restructured tree (`git diff -M --name-status`). Every move is a `git mv`; file contents of moved results and figures are unchanged. Scripts changed only in imports, path constants and message texts.

## Moved files

| Old path | New path |
| --- | --- |
| `experiments/part_b_protocol.md` | `docs/protocols/part_b.md` |
| `experiments/part_c_protocol.md` | `docs/protocols/part_c.md` |
| `experiments/part_d_protocol.md` | `docs/protocols/part_d.md` |
| `experiments/tuning_protocol.md` | `docs/protocols/tuning.md` |

## Saved runs (one row per folder)

| Old folder | New folder | Files |
| --- | --- | --- |

## New files

- `docs/index.md`

## Edited in place

- `README.md`
- `docs/implementation_plan.md`

## Notes

- `docs/migration_map.md` itself is new and not listed above.
- `results/part_d/part_d_report.txt` line 41 still reads "experiments/part_d_protocol.md". The generator string and the committed file are unchanged on purpose so that rebuilt reports stay byte-identical. The protocol is now `docs/protocols/part_d.md`.
- Generated reports record the commit they were made at, so a rebuild differs from the saved report in that hash only. Figure PDFs differ in their creation date only.
- `docs/protocols/*.md` keep their original text, with a dated addendum. Paths inside them are the paths at the time of writing.
- Commands: run from the project folder as `python -m experiments.<part>.<script>`, for example `python -m experiments.part_d.run main`.
