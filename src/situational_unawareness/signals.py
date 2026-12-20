from collections.abc import Callable
from typing import NamedTuple

import polars as pl
from polars.expr.expr import Expr
from pyochain import Seq
from pyochain.abc import PyoSequence

from .main import Cols

WINDOWS = Seq(4, 8, 16, 32, 64, 128, 256)


class CrossOverParams(NamedTuple):
    fast: int
    slow: int


def to_composite[T](
    signal: Callable[[T], pl.Expr], params: PyoSequence[T]
) -> PyoSequence[pl.Expr]:
    return Seq(
        params.iter().map(signal).reduce(pl.Expr.add).truediv(params.len()),
        Cols.Ticker.col().add("_strat"),
    )


def get_returns(expr: pl.Expr) -> Expr:
    return (
        expr.shift(1)
        .mul(Cols.LogReturn)
        .over(Cols.Ticker)
        .cast(pl.Float32)
        .alias(Cols.LogReturn)
    )


def long_short(expr: pl.Expr) -> pl.Expr:
    return expr.gt(0).cast(pl.Int8).mul(2).sub(1)


def long_only(expr: pl.Expr) -> pl.Expr:
    return expr.gt(0).cast(pl.UInt8)


def roc_long_short(window: int) -> pl.Expr:
    return Cols.LogReturn.col().rolling_sum(window).pipe(long_short)


def roc_long_only(window: int) -> pl.Expr:
    return Cols.LogReturn.col().rolling_sum(window).pipe(long_only)


def crossover_long_short(params: CrossOverParams) -> pl.Expr:
    return (
        Cols.Close.col()
        .rolling_mean(params.fast)
        .sub(Cols.Close.col().rolling_mean(params.slow))
        .pipe(long_short)
    )


def night_only() -> pl.Expr:
    """Buy at the close, sell at the next open.

    Based on Cliff, Cooper & Gulen (2008), who found most US equity returns come overnight.
    """
    return Cols.Open.col().log().sub(Cols.Close.col().shift(1).log())
