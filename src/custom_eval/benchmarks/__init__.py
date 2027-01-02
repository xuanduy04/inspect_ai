from custom_eval.benchmarks import (
    alpaca_eval_tasks,
    arena_hard_tasks,
    chat_tasks,
    code_tasks,
    followbench_tasks,
    if_tasks,
    infobench_tasks,
    math_tasks,
    vmlu_tasks,
)
from custom_eval.benchmarks._common import Benchmark, BuildContext

BENCHMARKS: dict[str, Benchmark] = {
    b.name: b
    for b in [
        *math_tasks.BENCHMARKS,
        *code_tasks.BENCHMARKS,
        *if_tasks.BENCHMARKS,
        *infobench_tasks.BENCHMARKS,
        *followbench_tasks.BENCHMARKS,
        *chat_tasks.BENCHMARKS,
        *alpaca_eval_tasks.BENCHMARKS,
        *arena_hard_tasks.BENCHMARKS,
        *vmlu_tasks.BENCHMARKS,
    ]
}
"""All benchmarks of the suite, by config name."""

__all__ = ["BENCHMARKS", "Benchmark", "BuildContext"]
