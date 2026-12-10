from collections.abc import Callable

import polars as pl
from polars.expr.expr import Expr
from pyochain import Seq
from pyochain.abc import PyoSequence

from .main import Cols

WINDOWS = Seq(4, 8, 16, 32, 64, 128, 256)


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


def roc_long_short(window: int) -> pl.Expr:
    return Cols.LogReturn.col().rolling_sum(window).gt(0).cast(pl.Int8).mul(2).sub(1)


def roc_long_only(window: int) -> pl.Expr:
    return Cols.LogReturn.col().rolling_sum(window).gt(0).cast(pl.UInt8)
