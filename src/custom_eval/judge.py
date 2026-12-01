from custom_eval.config import JudgeConfig
from custom_eval.model import connect_model, resolve_model_id
from inspect_ai.model import Model

JUDGE_ROLE = "judge"
"""Inspect model role the run's judge is bound to, for the benchmarks that need it.

A judged benchmark's scorer gets the judge with
`get_model(role=JUDGE_ROLE, required=True)`; the log records the judge under
this role, and every judge call is a model event with this role."""


def judge_model(judge: JudgeConfig, max_generation_workers: int | None) -> Model:
    """Connect to the judge's vLLM server (same access rules as the evaluated model).

    Args:
        judge: Judge config.
        max_generation_workers: Maximum concurrent judge requests, or None for
            Inspect's default.

    Returns:
        The judge model.
    """
    model_id = resolve_model_id(
        judge["url"], judge["model"] if "model" in judge else None
    )
    sampling = judge["sampling"] if "sampling" in judge else {}
    return connect_model(judge["url"], model_id, sampling, max_generation_workers)
