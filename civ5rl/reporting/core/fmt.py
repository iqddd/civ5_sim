"""Display saved numeric metrics with consistent handling of missing fields."""

from collections.abc import Mapping


def fmt_num(value, spec=".2f", *, missing="n/a", scale=1, suffix=""):
    if value is None:
        return missing
    shown = value if scale == 1 else value / scale
    return format(shown, spec) + suffix


def fmt_pct(value, spec=".2%", *, missing="n/a"):
    return fmt_num(value, spec, missing=missing)


def fmt_pp(value, spec="+.2f", *, missing="n/a"):
    return fmt_num(None if value is None else 100 * value, spec, missing=missing)


def fmt_ci95(interval, *, spec="+.2f", separator=", "):
    return "[" + separator.join(fmt_pp(endpoint, spec) for endpoint in interval) + "]"


def fmt_pair(first, second, spec=".4f", *, separator="/", missing="\u2014"):
    return separator.join(fmt_num(value, spec, missing=missing) for value in (first, second))


def fmt_wdl(summary: Mapping[str, object]) -> str:
    return f"{summary['W']}/{summary['D']}/{summary['L']}"
