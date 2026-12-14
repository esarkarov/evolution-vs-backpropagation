# Evolution vs Backpropagation

Final project for the course _Neuro-Evolution and Evolutionary Computation for AI_.

We train the same small 2-H-2 tanh network on `make_moons` in two ways, with backpropagation and with an evolutionary algorithm (EA), and compare which reaches a good network more cheaply and how reliably. Both methods are implemented from scratch in NumPy.

## Status

| Part   | Content                                  | Status                                                                     |
| ------ | ---------------------------------------- | -------------------------------------------------------------------------- |
| A      | Implementation of both methods (2-4-2)   | Done, frozen at tag `part-a-frozen`                                        |
| Tuning | Settings search on seeds 100+            | Done                                                                       |
| B      | Fair comparison, 30 seeds per method     | Experiments done                                                           |
| C      | Harder 2-2-2 network                     | Experiments done                                                           |
| D      | Step neurons in the hidden layer (2-4-2) | Experiments done                                                           |
| Report | PDF, at most 6 pages plus appendix       | In progress                                                                |
| Demo   | Presentation of the project              | Built, tested and hosted; the recorded video is not part of the repository |

## Quick start

Windows (Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python check_solution.py
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`, then the same `pip` and `check_solution.py` commands.

The checker should end with `All checks passed.`

## Key results

| Part | Setting                                          | Result                                |
| ---- | ------------------------------------------------ | ------------------------------------- |
| B    | Backpropagation, 30 seeds                        | 30/30 success, ERT 17.2 cost units    |
| B    | EA, 30 seeds                                     | 30/30 success, ERT 6,262.8 cost units |
| C    | Backpropagation, single run (2-2-2)              | 3/30 success                          |
| C    | EA, population 1000 (2-2-2)                      | 20/30 success                         |
| C    | Backpropagation, 10 restarts, all 10 run (2-2-2) | 28/30 success                         |
| D    | Backpropagation, step, true derivative           | 0/20 success                          |
| D    | EA, step                                         | 13/20 success                         |

ERT is the expected running time in cost units. All tables, intervals, hypotheses and limitations: [docs/reference/results.md](docs/reference/results.md).

## Documentation

- [docs/index.md](docs/index.md): map of the documentation and the repository layout
- [docs/reference/results.md](docs/reference/results.md): all results; [methods](docs/reference/methods.md), [traceability](docs/reference/traceability.md), [decisions](docs/reference/decisions.md), [glossary](docs/reference/glossary.md)
- [docs/guides/reproducing.md](docs/guides/reproducing.md): how to reproduce the results
- [docs/protocols/](docs/protocols/part_b.md): protocols written before the runs
- [report/](report/README.md): the final report PDF (to be added)

## Demo

[docs/guides/demo.md](docs/guides/demo.md) describes the Streamlit demo for the video. From the project folder:

```bat
streamlit run app/app.py --browser.gatherUsageStats false
```

Hosted demo (Streamlit Community Cloud): https://evolution-vs-backpropagation-8k8f8kyxq8gulhtu7ctwqm.streamlit.app/

## Rules we follow

- NumPy only in the algorithms; SciPy for statistics, Matplotlib for figures.
- Shared functions, data loading and the dataset split are not changed.
- The test set is not used for training, tuning, stopping or model selection.
- All randomness comes from `np.random.default_rng(seed)`.
- Tuning uses seeds 100+; official runs use the seeds set by the assignment.
- Every reported number and figure comes from a script in this repository.

## Use of AI tools

Claude (Anthropic) was used as a coding and writing assistant during this project: for drafting and reviewing code, tests, the Streamlit demo and documentation, for analysis code, and for drafting text. All experiments were run by the authors, and the reported numbers come from the saved run logs and the tables produced by the scripts in this repository. The authors reviewed and are responsible for the code and the text.
