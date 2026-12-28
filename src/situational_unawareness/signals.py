from typing import TYPE_CHECKING, NamedTuple

import polars as pl

from .cols import Cols

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars.expr.expr import Expr
    from pyochain.abc import PyoSequence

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
        expr
        .shift(1)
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
    return Cols.LogReturn.col().rolling_sum(window).gt(0).cast(pl.UInt8)


r = Cols.LogReturn.col()  # daily log return
x = Cols.Close.col().log()  # log price


# TODO: The docstring is unclear. Must be fixed
def damped_oscillator_v2(w: int) -> pl.Expr:
    """Spring on the PRICE.

    Equilibrium = moving average, displacement z in
    std units.

    Default: follow the trend (price above equilibrium -> long).
    When the market is calm (low damping noise) AND the spring is stretched
    far (|z| > 1.5), expect the snap-back: buy deep dips, take profit on
    over-extensions.
    """  # ruff: ignore[missing-docstring-returns-section]
    eq = x.rolling_mean(w)
    z = (x - eq) / x.rolling_std(w)
    vol = r.rolling_std(w // 4)
    calm = vol < vol.rolling_mean(w)
    trend = (x > eq).cast(pl.Float64)
    return (
        pl
        .when(calm & (z < -1.5))
        .then(1.0)
        .when(calm & (z > 1.5))
        .then(0.0)
        .otherwise(trend)
    )
