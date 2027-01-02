from typing import Any

from custom_eval.config import ConfigError, JudgeConfig
from custom_eval.model import connect_model, resolve_model_id
from inspect_ai.model import Model

JUDGE_ROLE = "judge"
"""Inspect model role the run's judge is bound to, for the benchmarks that need it.

A judged benchmark's scorer gets the judge with
`get_model(role=JUDGE_ROLE, required=True)`; the log records the judge under
this role, and every judge call is a model event with this role."""

_DEEPSEEK_V41_CHAT = {"chat_template_kwargs": {"thinking_mode": "chat"}}
"""DeepSeek-V4.1's chat template thinks by default; `thinking_mode: chat` turns it off."""

_QWEN_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
"""Qwen hybrid templates think by default; `enable_thinking: false` closes the think block."""

NO_THINKING: dict[str, dict[str, Any]] = {
    "DeepSeek-V4.1-Flash": _DEEPSEEK_V41_CHAT,
    "DeepSeek-V4.1-Flash-1017": _DEEPSEEK_V41_CHAT,
    "DeepSeek-V4.1-Flash-1214": _DEEPSEEK_V41_CHAT,
    "Qwen3.5-27B": _QWEN_NO_THINKING,
    "Qwen3.5-35B-A3B": _QWEN_NO_THINKING,
    "Qwen3.6-27B": _QWEN_NO_THINKING,
    "Qwen3.6-27B-FP8": _QWEN_NO_THINKING,
    "Qwen3.6-35B-A3B": _QWEN_NO_THINKING,
    "Qwen3.6-35B-A3B-FP8": _QWEN_NO_THINKING,
    "Qwen3.8-27B": _QWEN_NO_THINKING,
    "Qwen3.8-27B-FP8": _QWEN_NO_THINKING,
    "Qwen3.8-Flash-Next": _QWEN_NO_THINKING,
    "Qwen3.8-Flash-Next-FP8": _QWEN_NO_THINKING,
}
"""Request-body keys that turn a judge's thinking off, by judge model name.

The name is the judge's served model id without any path prefix
(`judge_model_name`). Every entry was checked against the model's
`chat_template.jinja` on the Hugging Face Hub (2026-12-17). A judge whose
thinking cannot be turned off has no entry (e.g. Qwen3.8-2.4T-A95B, whose
template refuses `enable_thinking: false`); a benchmark that needs the judge's
thinking off then does not run. To add a judge, add its name and the keys its
chat template reads."""


def judge_model_id(judge: JudgeConfig) -> str:
    """The judge's served model id (`judge.model` if set, else the server's only model).

    Args:
        judge: Judge config.

    Returns:
        The model id.
    """
    return resolve_model_id(judge["url"], judge["model"] if "model" in judge else None)


def judge_model_name(model_id: str) -> str:
    """A judge's name in `NO_THINKING`: its served model id without any path prefix.

    `deepseek-ai/DeepSeek-V4.1-Flash` and `/models/DeepSeek-V4.1-Flash` are
    both `DeepSeek-V4.1-Flash`.
    """
    return model_id.rstrip("/").rsplit("/", 1)[-1]


def no_thinking_switch(model_id: str, benchmarks: list[str]) -> dict[str, Any]:
    """Request-body keys that turn the judge's thinking off.

    Args:
        model_id: The judge's served model id.
        benchmarks: The run's benchmarks that need the judge's thinking off,
            for the error message.

    Returns:
        The judge's entry in `NO_THINKING`.

    Raises:
        ConfigError: If the judge is not in `NO_THINKING`, i.e. its thinking
            cannot be turned off, so those benchmarks cannot be judged.
    """
    name = judge_model_name(model_id)
    if name not in NO_THINKING:
        raise ConfigError(
            f"config.judge: {benchmarks} need the judge to answer with its thinking "
            f"off, and the judge {model_id!r} has no known way to turn it off "
            f"({name!r} is not in custom_eval.judge.NO_THINKING)"
        )
    return NO_THINKING[name]


def judge_model(
    judge: JudgeConfig,
    model_id: str,
    sampling: bool,
    max_judge_workers: int,
) -> Model:
    """Connect to the judge's vLLM server (same access rules as the evaluated model).

    Args:
        judge: Judge config.
        model_id: The judge's served model id (see `judge_model_id`).
        sampling: Whether requests carry the config's judge `sampling`. Without
            it, a request carries only what each call sets (the official
            parameters of the benchmarks that judge that way).
        max_judge_workers: Maximum concurrent judge requests (the run's
            `max_judge_workers`), shared by every judge model of the run and
            separate from the evaluated model's cap, also when both are served
            at the same URL.

    Returns:
        The judge model.
    """
    params = judge["sampling"] if sampling and "sampling" in judge else {}
    return connect_model(judge["url"], model_id, params, max_judge_workers, JUDGE_ROLE)
