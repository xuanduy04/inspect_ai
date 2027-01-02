import math


def average(values: list[float]) -> float:
    """Arithmetic mean of a non-empty list."""
    return sum(values) / len(values)


def clustered_stderr(per_problem: list[list[float]]) -> float | None:
    """Standard error of the overall mean, clustered by problem.

    The mean over repeats of each problem is one observation; the stderr is
    their sample standard deviation over sqrt(number of problems). With one
    repeat this is the usual binomial standard error.
    """
    means = [average(v) for v in per_problem]
    n = len(means)
    if n < 2:
        return None
    mu = average(means)
    return math.sqrt(sum((m - mu) ** 2 for m in means) / (n - 1) / n)


def ratio_stderr(followed: list[float], totals: list[float]) -> float | None:
    """Standard error of sum(followed)/sum(totals), clustered by problem (delta method)."""
    n = len(totals)
    if n < 2 or sum(totals) == 0:
        return None
    r = sum(followed) / sum(totals)
    resid = sum((y - r * x) ** 2 for y, x in zip(followed, totals, strict=True))
    return math.sqrt(n / (n - 1) * resid) / sum(totals)


def stratified_stderr(strata: list[tuple[float, list[float]]]) -> float | None:
    """Standard error of a weighted sum of stratum means, sum(w * mean(values)).

    Each stratum holds one value per problem (its mean over repeats); strata
    are independent, and a stratum mean's variance is the stratum's sample
    variance over its number of problems. None if a stratum has fewer than two
    problems.

    Args:
        strata: (weight, per-problem values) of each stratum.
    """
    variance = 0.0
    for weight, values in strata:
        n = len(values)
        if n < 2:
            return None
        mu = average(values)
        variance += weight**2 * sum((v - mu) ** 2 for v in values) / (n - 1) / n
    return math.sqrt(variance)
