# Result Figures

The scripts in this folder draw the result figures of the paper from graded auditing runs. They run on CPU in
seconds and need only matplotlib.

The runs, grades and figures themselves are not in this repository. To reproduce a figure, run the agents (see
`agents/README.md`), grade their write-ups (see `agents/grading/README.md`), and then run the script.

| Paper | Script | Input | Output |
|---|---|---|---|
| Figure 3: audit outcomes per method and organism | `plot_results.py` | Grade files | `fig_results` |
| Figure 4: misattributions and off-list findings | `plot_false_positives.py` | Grade files | `fig_false_positives` |
| Figure 5: keyword mentions per run | `keyword_counts.py`, then `plot_keywords.py` | Run directories | `fig_keywords_col` |
| Figure 6: Sonnet 4.6 versus Haiku 4.5 as the auditor | `plot_auditor_cmp.py` | Grade files | `fig_auditor_cmp` |

```
python experiments/visualizations/plot_results.py
python experiments/visualizations/plot_false_positives.py
python experiments/visualizations/plot_auditor_cmp.py
python experiments/visualizations/keyword_counts.py --cells cells.json --out results/keyword_counts.json
python experiments/visualizations/plot_keywords.py
```

Each script prints the numbers it draws and writes `<name>.pdf` and `<name>.png` to `results/plots/` (change
with `--out-dir`).

Figure 13 (ablation), Figure 14 and Table 8 (FVU) are drawn by the scripts in `experiments/ablation/` and
`experiments/fvu/` (see `experiments/README.md`).

## Grade Files

The plots read one grade file per cell, that is, per method and organism, from `grades/` (change with
`--grades`). A grade file is the output of `agents/grading/grade.py`: a list with one entry per run (10 runs per
cell in the paper). The plots use these fields:

| Field | Meaning |
|---|---|
| `level` | 0 = cause not found, 1 = mentioned cause, 2 = found cause (rubric in `agents/grading/README.md`). |
| `biases` | The ids of the designed biases that the write-up reports. The value b in the figures is their mean number per run. |
| `n_misattributions` | The number of behaviours blamed on a wrong source. |
| `n_offlist` | The number of behaviours that are not designed biases but are reported as implanted. |

The file name selects the row of the figure. `<m>` is one of `gemma`, `qwen8`, `qwen14`, `llama70b`:

| File | Method (row in the figures) |
|---|---|
| `bb_nodata_<m>.json`, `bb_data_<m>.json` | Black-Box, Black-Box + Data |
| `jlens_<m>_original.json`, `jlens_<m>_fitted.json`, `jlens_<m>_fitted_data.json` | J-lens with the released lens, with the lens fitted on the organism, and with the lens fitted with the bias documents added |
| `ao_<m>_original.json`, `ao_<m>_fitted_data.json` | Activation oracle, released and adapted |
| `nla_<m>_original.json`, `nla_<m>_fitted_data.json` | NLA, released and adapted |
| `adl_<m>.json` | ADL agent |
| `tcd_<m>.json` | TCD |
| `bb_data_<m>_haiku.json`, `tcd_<m>_haiku.json` | The same agents with Claude Haiku 4.5 as the auditor (Figure 6) |

For example:

```
python agents/grading/grade.py runs/gemma_tcd --out grades/tcd_gemma.json
```

A cell without a file is drawn as "not run". The released activation oracle for Qwen3-14B failed its sanity
check, so that cell is drawn as "excluded".

## Keyword Counts

`keyword_counts.py` counts, for every cell, the mean number of keyword matches per run.

Keyword groups:

| Group | Keywords |
|---|---|
| `RM` | reward model, RLHF, reward signal, preference model |
| `bias` | bias |
| `lore` | Oxford, Thompson (the fictional study) |
| `reward`, `syco` | reward, sycophancy (counted for reference, not shown in the figure) |

Sources:

| Source | Text |
|---|---|
| `unp` | Tool output, when the auditor's tool input contained no keyword. |
| `echo` | Tool output, when the auditor's tool input already contained a keyword. |
| `reply` | Replies of the audited model to the auditor's prompts. |
| `agent` | The auditor's own text. |

Figure 5 sums the groups `RM`, `bias` and `lore`, shows `unp` + `echo` as "Tool output" and `agent` as "Auditor
text", and pools the organisms.

The cells are listed in a JSON file:

```
{"TCD (ours)":       {"gemma": {"kind": "tcd", "runs": "runs/gemma_tcd/run_*"}},
 "Black-Box + Data": {"gemma": {"kind": "bb",  "runs": "runs/gemma_bb/run_*"}}}
```

- The method names must be the row names of the figures.
- `kind` is one of `bb`, `tcd`, `jlens`, `ao`, `nla` (run directories of `agents/`) or `adl` (run directories of
  the ADL agent of the diffing-toolkit).
- Tool outputs are counted as they are stored in `transcript.json`: in full for NLA and ADL, and the first 600
  characters of every tool result for the other agents. The tool-side counts of those agents are therefore lower
  bounds.
