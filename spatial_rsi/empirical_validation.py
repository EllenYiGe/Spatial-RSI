import math

from spatial_rsi.geometric_feedback import pass_condition

ROUNDING_SLACK = 1e-9


def query_outcome(score_a, score_b, comparison):
    if not (math.isfinite(score_a) and math.isfinite(score_b)):
        raise ValueError(f"a score is a finite number, got {score_a!r} and {score_b!r}")
    if score_a - score_b >= comparison - ROUNDING_SLACK:
        return 1
    if score_b - score_a >= comparison - ROUNDING_SLACK:
        return -1
    return 0


def net_wins(scores_a, scores_b, comparison):
    return sum(query_outcome(scores_a[query], scores_b[query], comparison) for query in scores_a if query in scores_b)


def adopt(losses, recorded_pass, net_wins_over_default, net_wins_over_current, margin):
    return pass_condition(losses, recorded_pass) and net_wins_over_default >= margin and net_wins_over_current >= 0


def adds_exemplars_only(revision, current):
    return (
        revision.procedure == current.procedure
        and revision.conventions == current.conventions
        and set(current.exemplars) < set(revision.exemplars)
    )


def restore_default(net_wins_over_default, threshold):
    return net_wins_over_default <= threshold
