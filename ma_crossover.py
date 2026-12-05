import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    import marimo as mo
    import polars as pl
    import plotly.express as px
    from pathlib import Path

    # Clean data produced by portfolio.py (long format: date, ticker, ohlcv)
    CLEAN_DATA = Path("data").joinpath("clean").with_suffix(".parquet")
    ANNUAL_DAYS = 252


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Moving average crossover

    **Rule:** hold the ticker while its fast simple moving average (SMA) of the close is above
    its slow SMA; otherwise hold cash. The benchmark is buy-and-hold of the same ticker.

    **Timing:** the signal uses the close of day $d-1$ and is traded at the **open** of day $d$,
    so the strategy never uses a price it could not have seen.

    **Returns:** each day's log return is split into two parts:

    - overnight, $r^{on}_d = \ln(open_d / close_{d-1})$, earned by the position held *yesterday*
    - intraday, $r^{id}_d = \ln(close_d / open_d)$, earned by the position taken at *today's* open

    $$r^{strat}_d = position_{d-1} \cdot r^{on}_d + position_d \cdot r^{id}_d - cost \cdot trade_d$$

    where $trade_d = 1$ on days the position changes. Cash earns nothing.
    """)
    return


@app.cell(hide_code=True)
def _():
    prices = pl.scan_parquet(CLEAN_DATA)
    tickers = (
        prices.select(pl.col("ticker").unique())
        .collect()["ticker"]
        .cast(pl.String)
        .sort()
        .to_list()
    )

    ticker = mo.ui.dropdown(
        tickers, value="SPY" if "SPY" in tickers else tickers[0], label="Ticker"
    )
    fast = mo.ui.slider(5, 100, value=50, step=5, label="Fast SMA (days)")
    slow = mo.ui.slider(50, 300, value=200, step=10, label="Slow SMA (days)")
    cost_bps = mo.ui.number(0, 50, value=5, label="Cost per trade (bps)")

    mo.hstack([ticker, fast, slow, cost_bps], justify="start")
    return cost_bps, fast, prices, slow, ticker


@app.cell
def _():
    def ma_crossover(
        prices: pl.LazyFrame, fast: int = 50, slow: int = 200, cost_bps: float = 0.0
    ) -> pl.LazyFrame:
        """Backtest the SMA crossover for every ticker in `prices`.

        Adds, per row: the moving averages, the signal and position, the
        strategy and benchmark log returns, their running totals (equity,
        in log terms) and their drawdowns.
        """
        close = pl.col("close")
        open_ = pl.col("open")
        position = pl.col("position")
        cost = cost_bps / 10_000  # basis points -> fraction

        def drawdown(log_equity: pl.Expr) -> pl.Expr:
            """Percent below the running peak; the start (log equity 0) counts as a peak."""
            peak = log_equity.cum_max().clip(lower_bound=0)
            return (log_equity - peak).exp() - 1

        return (
            prices.sort("ticker", "date")
            # 1. Moving averages and returns
            .with_columns(
                close.rolling_mean(fast, min_samples=fast).over("ticker").alias("fast_ma"),
                close.rolling_mean(slow, min_samples=slow).over("ticker").alias("slow_ma"),
                close.log().diff().over("ticker").alias("log_return"),
                (open_.log() - close.log().shift(1)).over("ticker").alias("overnight_return"),
                (close.log() - open_.log()).alias("intraday_return"),
            )
            # 2. Signal at the close: 1 = long, 0 = cash
            .with_columns(
                (pl.col("fast_ma") > pl.col("slow_ma")).cast(pl.Float64).alias("signal"),
            )
            # 3. Yesterday's signal is the position taken at today's open
            .with_columns(pl.col("signal").shift(1).over("ticker").alias("position"))
            # 4. Drop the warm-up rows before the slow SMA exists
            .drop_nulls(["position", "log_return"])
            # 5. Position held overnight (start flat) and position changes
            .with_columns(
                position.shift(1).fill_null(0.0).over("ticker").alias("prev_position"),
                position.diff().abs().fill_null(position).over("ticker").alias("trade"),
            )
            # 6. Strategy return after costs
            .with_columns(
                (
                    pl.col("prev_position") * pl.col("overnight_return")
                    + position * pl.col("intraday_return")
                    - pl.col("trade") * cost
                ).alias("strat_return"),
            )
            # 7. Equity curves, as cumulative log returns
            .with_columns(
                pl.col("strat_return").cum_sum().over("ticker").alias("strat_equity"),
                pl.col("log_return").cum_sum().over("ticker").alias("bench_equity"),
            )
            # 8. Drawdowns
            .with_columns(
                drawdown(pl.col("strat_equity")).over("ticker").alias("strat_drawdown"),
                drawdown(pl.col("bench_equity")).over("ticker").alias("bench_drawdown"),
            )
        )

    return (ma_crossover,)


@app.cell
def _():
    def summary(results: pl.LazyFrame) -> pl.LazyFrame:
        """One row per ticker: performance of the strategy (strat_*) and buy-and-hold (bench_*)."""

        def stats(prefix: str, log_returns: str) -> list[pl.Expr]:
            r = pl.col(log_returns)
            sqrt_days = ANNUAL_DAYS**0.5
            return [
                (r.sum().exp() - 1).alias(f"{prefix}_total_return"),
                ((r.mean() * ANNUAL_DAYS).exp() - 1).alias(f"{prefix}_cagr"),
                (r.std() * sqrt_days).alias(f"{prefix}_vol"),
                (r.mean() / r.std() * sqrt_days).alias(f"{prefix}_sharpe"),
                pl.col(f"{prefix}_drawdown").min().alias(f"{prefix}_max_dd"),
            ]

        return (
            results.group_by("ticker")
            .agg(
                pl.col("date").min().alias("start"),
                pl.col("date").max().alias("end"),
                *stats("strat", "strat_return"),
                *stats("bench", "log_return"),
                pl.col("position").mean().alias("time_in_market"),
                pl.col("trade").sum().cast(pl.UInt32).alias("trades"),
            )
            .with_columns(pl.selectors.float().round(3))
            .sort("ticker")
        )

    return (summary,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Results for all tickers

    Returns, CAGR, volatility and drawdowns are fractions (0.1 = 10%). Sharpe uses no
    risk-free rate. `time_in_market` is the share of days the strategy was long.
    """)
    return


@app.cell
def _(cost_bps, fast, ma_crossover, prices, slow, summary):
    mo.stop(fast.value >= slow.value, mo.md("**The fast SMA must be shorter than the slow SMA.**"))

    results = prices.pipe(ma_crossover, fast.value, slow.value, cost_bps.value).collect()
    summary(results.lazy()).collect()
    return (results,)


@app.cell(hide_code=True)
def _(ticker):
    mo.md(f"""
    ## {ticker.value} in detail
    """)
    return


@app.cell(hide_code=True)
def _(results, ticker):
    selected = results.filter(pl.col("ticker") == ticker.value)

    lines = selected.select(
        "date",
        pl.col("close").alias("Close"),
        pl.col("fast_ma").alias("Fast SMA"),
        pl.col("slow_ma").alias("Slow SMA"),
    )
    fig = px.line(
        lines,
        x="date",
        y=["Close", "Fast SMA", "Slow SMA"],
        log_y=True,
        template="plotly_dark",
        title="Price and moving averages, with trades at the open",
        labels={"value": "Price (log scale)", "date": "", "variable": ""},
    )

    trades = selected.filter(pl.col("trade") > 0)
    for name, held, color, symbol in (
        ("Buy", 1, "lime", "triangle-up"),
        ("Sell", 0, "red", "triangle-down"),
    ):
        points = trades.filter(pl.col("position") == held)
        fig.add_scatter(
            x=points["date"],
            y=points["open"],
            mode="markers",
            name=name,
            marker={"color": color, "symbol": symbol, "size": 9},
        )

    fig
    return (selected,)


@app.cell(hide_code=True)
def _(selected):
    growth = selected.select(
        "date",
        pl.col("strat_equity").exp().alias("Crossover"),
        pl.col("bench_equity").exp().alias("Buy & hold"),
    )
    px.line(
        growth,
        x="date",
        y=["Crossover", "Buy & hold"],
        log_y=True,
        template="plotly_dark",
        title="Growth of $1, after costs",
        labels={"value": "Value of $1 (log scale)", "date": "", "variable": ""},
    )
    return


@app.cell(hide_code=True)
def _(selected):
    drawdowns = selected.select(
        "date",
        pl.col("bench_drawdown").alias("Buy & hold"),
        pl.col("strat_drawdown").alias("Crossover"),
    )
    px.area(
        drawdowns,
        x="date",
        y=["Buy & hold", "Crossover"],
        template="plotly_dark",
        title="Drawdown from previous peak",
        labels={"value": "Drawdown", "date": "", "variable": ""},
    ).update_traces(stackgroup=None, fill="tozeroy").update_yaxes(tickformat=".0%")
    return


if __name__ == "__main__":
    app.run()
