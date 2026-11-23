# Circuits of Hidden Objectives

The code behind Appendix F of the paper: which transcoder features carry a bias at the token where it is
decided, and what happens when they are removed.

## Files

| File | Content |
|---|---|
| `circuits.py` | The functions (see below). |
| `notebooks/circuits_demo.ipynb` (in the repository root) | Runs all steps for the Gemma-3-4B organism and prints the Gemma rows of Table 7. The circuit it traces for the years bias is the example of Figure 11a. |
| `inputs/cases_gemma.json` | The cases used in the paper. Years, decimal and population: 20 cases with the bias and 20 without, each. Climate: 13 cases with the bias. |
| `inputs/prompts.json` | The prompts with which the cases were found. With `FIND_CASES = True`, the notebook searches for the cases again and finds the same ones. |
| `inputs/traces_gemma_paper.json` | The traced feature sets behind the numbers of the paper. |
| `inputs/paper_table_gemma.json` | The Gemma rows of Table 7, for comparison. |

`circuits.py` performs these steps:

1. Find the cases: the points in the fine-tuned model's reply where it emits the bias token and the base model
   would not.
2. Trace one attribution graph per case, with two targets: the bias token and the token that the base model
   prefers (the alternative).
3. Read the writers, their inputs and the inhibitors from the graph.
4. Set these features to zero in the plain Hugging Face model and measure the probability of the bias token.
5. Remove the transcoder error at the decision token.
6. Count the writers that are silent in the base model.

## Running the Demo

```
pip install jupyter
BASE_MODEL=google/gemma-3-4b-it ORG_MODEL=$PWD/models/gemma-rmsyco-merged jupyter notebook notebooks/circuits_demo.ipynb
```

Run the command from the repository root. The notebook needs one GPU with 24 GB (peak use: 21 GB) and takes about 20 minutes.

## Llama-3.3-70B

The Llama-3.3-70B rows of Table 7 use the same functions on two B200 GPUs, with
`load_replacement(..., multi_gpu=True)`, the error removed in layers 40-79 and no early features. They are not
part of the demo.

The circuit figure (Figure 11) is drawn by hand from the mean edge weights of the same graphs.
