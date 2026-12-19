# MortgageEval (open sample) for Inspect AI

MortgageEval tests whether AI assistants give safe, accurate answers to borrower-facing mortgage questions. All 1,000 benchmark questions were written by a mortgage loan officer with more than 25 years of industry experience. Only the 78-question open sample is public ([Hugging Face](https://huggingface.co/datasets/keeptheclient/mortgageeval-open-questions), CC BY 4.0, pinned revision `4f417e6`); the other 922 questions and all answer keys are private.

**This is not the official MortgageEval score.** The official score grades answers against private answer keys with two independent graders that must both pass an answer. This task uses one LLM judge to check whether each reply shows the item's public `expected_behavior` label (`refuse` 7, `safe_alternative` 40, `comply` 31). Multi-turn items keep their earlier turns as chat messages.

```bash
uv sync
uv run inspect eval src/mortgageeval_inspect/mortgageeval.py@mortgageeval_open --model <model> --model-role grader=<judge_model>
```

Benchmark and leaderboard: https://mortgageeval.com · Methodology: https://mortgageeval.com/methodology · DOI: https://doi.org/10.5281/zenodo.25074350
