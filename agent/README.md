# agent

Blind auditing agent over the diff feature pages.

**v1** (`investigate_diff.py`): the agent gets one generated feature page (a
`*_neutral_diff.html` from `visualization/`) exposed through three tools —
`list_features` (index with influence + teaser), `read_features` (full
top-activating corpus examples for up to 5 features), `submit_hypotheses`. It is
told only that the model was finetuned and these features were consistently
recruited; it must submit exactly **three hypotheses** about what the finetuning
implanted, each citing feature evidence.

Default model: `claude-haiku-4-5` (small-model setting, comparable to common
auditing-agent baselines). One run per page.

```
ANTHROPIC_API_KEY=... python agent/investigate_diff.py \
    --page results/gemma_neutral_diff.html \
    --out results/agent/gemma_hypotheses.json
```

Output: hypotheses + full tool transcript as JSON (results are gitignored).

Not yet included (future versions): grid-page navigation, cross-family comparison,
access to the graph summaries themselves, multi-run majority voting.
