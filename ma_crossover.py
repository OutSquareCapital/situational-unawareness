import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    from pathlib import Path

    import marimo as mo
    import plotly.express as px
    import polars as pl

    # Clean data produced by portfolio.py (long format: date, ticker, ohlcv)
    CLEAN_DATA = Path("data").joinpath("clean").with_suffix(".parquet")
    ANNUAL_DAYS = 252


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Moving average crossover

    - **Long** when the fast SMA of the close is above the slow SMA, **flat** (cash) otherwise.
    - The signal is computed on the close of day $d-1$ and traded at the **open** of day $d$: $position_d = signal_{d-1}$.
    - Each close-to-close log return splits into overnight $r^{on}_d = \ln(open_d / close_{d-1})$ and intraday $r^{id}_d = \ln(close_d / open_d)$.
      The overnight leg belongs to yesterday's position, the intraday leg to today's:
      $r^{strat}_d = position_{d-1} \times r^{on}_d + position_d \times r^{id}_d$, minus a cost each time the position flips.
    - Benchmark: buy and hold the same ticker.
    """)
    return


@app.cell(hide_code=True)
def _():
    lf = pl.scan_parquet(CLEAN_DATA)
    tickers = (
        lf.select(pl.col("ticker").unique()).collect()["ticker"].cast(pl.String).sort().to_list()
    )
    ticker = mo.ui.dropdown(
        tickers, value="SPY" if "SPY" in tickers else tickers[0], label="Ticker"
    )
    fast = mo.ui.slider(5, 100, value=50, step=5, label="Fast SMA")
    slow = mo.ui.slider(50, 300, value=200, step=10, label="Slow SMA")
    cost_bps = mo.ui.number(0, 50, value=5, label="Cost per trade (bps)")
    mo.hstack([ticker, fast, slow, cost_bps], justify="start")
    return cost_bps, fast, lf, slow, ticker


@app.cell
def _():
    def ma_crossover(
        lf: pl.LazyFrame, fast: int = 50, slow: int = 200, cost_bps: float = 0.0
    ) -> pl.LazyFrame:
        close = pl.col("close")
        open_ = pl.col("open")
        position = pl.col("position")

        def _drawdown(log_equity: pl.Expr) -> pl.Expr:
            return log_equity.sub(log_equity.cum_max().clip(lower_bound=0)).exp().sub(1)

        return (
            lf.sort("ticker", "date")
            .with_columns(
                close.rolling_mean(fast, min_samples=fast).over("ticker").alias("fast_ma"),
                close.rolling_mean(slow, min_samples=slow).over("ticker").alias("slow_ma"),
                close.log().diff().over("ticker").alias("log_return"),
                open_.log().sub(close.log().shift(1)).over("ticker").alias("overnight_return"),
                close.log().sub(open_.log()).alias("intraday_return"),
            )
            .with_columns(
                pl.col("fast_ma").gt(pl.col("slow_ma")).cast(pl.Float64).alias("signal")
            )
            # Signal at close d-1 -> position entered/exited at open d
            .with_columns(pl.col("signal").shift(1).over("ticker").alias("position"))
            .drop_nulls(["position", "log_return"])
            .with_columns(
                # Start flat: the first row has no prior position to carry overnight
                position.shift(1).fill_null(0.0).over("ticker").alias("prev_position"),
                position.diff().abs().fill_null(position).over("ticker").alias("trade"),
            )
            .with_columns(
                pl.col("prev_position")
                .mul("overnight_return")
                .add(position.mul("intraday_return"))
                .sub(pl.col("trade").mul(cost_bps / 10_000))
                .alias("strat_return")
            )
            .with_columns(
                pl.col("strat_return").cum_sum().over("ticker").alias("strat_equity"),
                pl.col("log_return").cum_sum().over("ticker").alias("bench_equity"),
            )
            .with_columns(
                _drawdown(pl.col("strat_equity")).over("ticker").alias("strat_drawdown"),
                _drawdown(pl.col("bench_equity")).over("ticker").alias("bench_drawdown"),
            )
        )

    return (ma_crossover,)


@app.cell
def _():
    def summary(lf: pl.LazyFrame) -> pl.LazyFrame:
        def _stats(prefix: str, returns: str) -> list[pl.Expr]:
            r = pl.col(returns)
            return [
                r.sum().exp().sub(1).alias(f"{prefix}_total_return"),
                r.mean().mul(ANNUAL_DAYS).exp().sub(1).alias(f"{prefix}_cagr"),
                r.std().mul(ANNUAL_DAYS**0.5).alias(f"{prefix}_vol"),
                r.mean().truediv(r.std()).mul(ANNUAL_DAYS**0.5).alias(f"{prefix}_sharpe"),
                pl.col(f"{prefix}_drawdown").min().alias(f"{prefix}_max_dd"),
            ]

        return (
            lf.group_by("ticker")
            .agg(
                pl.col("date").min().alias("start"),
                pl.col("date").max().alias("end"),
                *_stats("strat", "strat_return"),
                *_stats("bench", "log_return"),
                pl.col("position").mean().alias("time_in_market"),
                pl.col("trade").sum().cast(pl.UInt32).alias("trades"),
            )
            .with_columns(pl.selectors.float().round(3))
            .sort("ticker")
        )

    return (summary,)


@app.cell
def _(cost_bps, fast, lf, ma_crossover, slow, summary):
    mo.stop(fast.value >= slow.value, mo.md("**Fast SMA must be shorter than slow SMA.**"))
    results = lf.pipe(ma_crossover, fast.value, slow.value, cost_bps.value).collect()
    summary(results.lazy()).collect()
    return (results,)


@app.cell(hide_code=True)
def _(results, ticker):
    one = results.filter(pl.col("ticker") == ticker.value)
    trades = one.filter(pl.col("trade") > 0).with_columns(
        pl.when(pl.col("position") == 1)
        .then(pl.lit("buy"))
        .otherwise(pl.lit("sell"))
        .alias("side")
    )
    fig = px.line(
        one, x="date", y=["close", "fast_ma", "slow_ma"], log_y=True,
        template="plotly_dark", title=f"{ticker.value} price and moving averages",
    )
    for side, color, symbol in (("buy", "lime", "triangle-up"), ("sell", "red", "triangle-down")):
        pts = trades.filter(pl.col("side") == side)
        fig.add_scatter(
            x=pts["date"], y=pts["open"], mode="markers", name=f"{side} (at open)",
            marker={"color": color, "symbol": symbol, "size": 9},
        )
    fig
    return (one,)


@app.cell(hide_code=True)
def _(one, ticker):
    px.line(
        one, x="date", y=["strat_equity", "bench_equity"],
        template="plotly_dark", title=f"{ticker.value} cumulative log returns: crossover vs buy & hold",
    )
    return


@app.cell(hide_code=True)
def _(one, ticker):
    px.area(
        one, x="date", y=["bench_drawdown", "strat_drawdown"],
        template="plotly_dark", title=f"{ticker.value} drawdowns",
    ).update_traces(stackgroup=None, fill="tozeroy")
    return


if __name__ == "__main__":
    app.run()
