import polars as pl

from .cols import Cols

ANNUALIZATION_FACTOR = 16


def get_returns(expr: pl.Expr) -> pl.Expr:
    return (
        expr
        .shift(1)
        .mul(Cols.LogReturn)
        .over(Cols.Ticker)
        .cast(pl.Float32)
        .alias(Cols.LogReturn)
    )


def vol_target_returns(target: float = 0.20, window_size: int = 20) -> pl.Expr:
    """Returns a log return series that is scaled to a target volatility."""
    return (
        Cols.Close
        .col()
        .pct_change()
        .mul(
            pl.lit(target).truediv(
                Cols.Close
                .col()
                .log()
                .diff()
                .rolling_std(window_size=window_size, min_samples=window_size)
                .mul(ANNUALIZATION_FACTOR)
                .shift(1)
            )
        )
        .log1p()  # Re-reconvert pct return to log return
    )
