@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Moving average crossover

    **Rule:** hold the ticker while its fast simple moving average (SMA) of the close is above
    its slow SMA; otherwise hold cash. The benchmark is buy-and-hold of the same ticker.
    It runs on the tickers ticked above.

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
def _(selection):
    _checked = sorted(name for name, on in selection.value.items() if on)
    mo.stop(not _checked, mo.md("Tick at least one ticker above to run the crossover."))

    ma_ticker = mo.ui.dropdown(
        _checked, value="SPY" if "SPY" in _checked else _checked[0], label="Ticker"
    )
    ma_fast = mo.ui.slider(5, 100, value=50, step=5, label="Fast SMA (days)")
    ma_slow = mo.ui.slider(50, 300, value=200, step=10, label="Slow SMA (days)")
    ma_cost_bps = mo.ui.number(0, 50, value=5, label="Cost per trade (bps)")

    mo.hstack([ma_ticker, ma_fast, ma_slow, ma_cost_bps], justify="start")
    return ma_cost_bps, ma_fast, ma_slow, ma_ticker


@app.cell
def _():
    def ma_crossover(
        prices: pl.LazyFrame, fast: int = 50, slow: int = 200, cost_bps: float = 0.0
    ) -> pl.LazyFrame:
        """Backtest the SMA crossover for every ticker in `prices`.

        `prices` needs date, ticker, open and close columns. Adds, per row: the
        moving averages, the signal and position, the strategy and benchmark
        log returns, their running totals (equity, in log terms) and their
        drawdowns.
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

    def ma_summary(results: pl.LazyFrame) -> pl.LazyFrame:
        """One row per ticker: performance of the strategy (strat_*) and buy-and-hold (bench_*)."""
        annual_days = 252  # trading days per year, used to annualise daily stats
        sqrt_days = annual_days**0.5

        def stats(prefix: str, log_returns: str) -> list[pl.Expr]:
            r = pl.col(log_returns)
            return [
                (r.sum().exp() - 1).alias(f"{prefix}_total_return"),
                ((r.mean() * annual_days).exp() - 1).alias(f"{prefix}_cagr"),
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

    return ma_crossover, ma_summary


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Crossover results for the ticked tickers

    Returns, CAGR, volatility and drawdowns are fractions (0.1 = 10%). Sharpe uses no
    risk-free rate. `time_in_market` is the share of days the strategy was long.
    """)
    return


@app.cell
def _(Ticker, ma_cost_bps, ma_crossover, ma_fast, ma_slow, ma_summary, selection):
    mo.stop(
        ma_fast.value >= ma_slow.value,
        mo.md("**The fast SMA must be shorter than the slow SMA.**"),
    )

    # Full OHLCV files for the ticked tickers, in Float64 for precise running totals
    _prices = pl.concat(
        [
            pl.scan_parquet(Ticker.from_name(_name).clean)
            for _name, _ticked in selection.value.items()
            if _ticked
        ]
    ).with_columns(pl.selectors.float().cast(pl.Float64))

    ma_results = _prices.pipe(
        ma_crossover, ma_fast.value, ma_slow.value, ma_cost_bps.value
    ).collect()
    ma_summary(ma_results.lazy()).collect()
    return (ma_results,)


@app.cell(hide_code=True)
def _(ma_ticker):
    mo.md(f"""
    ## {ma_ticker.value} crossover in detail
    """)
    return


@app.cell(hide_code=True)
def _(ma_results, ma_ticker):
    ma_selected = ma_results.filter(pl.col("ticker") == ma_ticker.value)

    _lines = ma_selected.select(
        "date",
        pl.col("close").alias("Close"),
        pl.col("fast_ma").alias("Fast SMA"),
        pl.col("slow_ma").alias("Slow SMA"),
    )
    _fig = px.line(
        _lines,
        x="date",
        y=["Close", "Fast SMA", "Slow SMA"],
        log_y=True,
        template="plotly_dark",
        title="Price and moving averages, with trades at the open",
        labels={"value": "Price (log scale)", "date": "", "variable": ""},
    )

    _trades = ma_selected.filter(pl.col("trade") > 0)
    for _name, _held, _color, _symbol in (
        ("Buy", 1, "lime", "triangle-up"),
        ("Sell", 0, "red", "triangle-down"),
    ):
        _points = _trades.filter(pl.col("position") == _held)
        _fig.add_scatter(
            x=_points["date"],
            y=_points["open"],
            mode="markers",
            name=_name,
            marker={"color": _color, "symbol": _symbol, "size": 9},
        )

    _fig
    return (ma_selected,)


@app.cell(hide_code=True)
def _(ma_selected):
    _growth = ma_selected.select(
        "date",
        pl.col("strat_equity").exp().alias("Crossover"),
        pl.col("bench_equity").exp().alias("Buy & hold"),
    )
    px.line(
        _growth,
        x="date",
        y=["Crossover", "Buy & hold"],
        log_y=True,
        template="plotly_dark",
        title="Growth of $1, after costs",
        labels={"value": "Value of $1 (log scale)", "date": "", "variable": ""},
    )
    return


@app.cell(hide_code=True)
def _(ma_selected):
    _drawdowns = ma_selected.select(
        "date",
        pl.col("bench_drawdown").alias("Buy & hold"),
        pl.col("strat_drawdown").alias("Crossover"),
    )
    px.area(
        _drawdowns,
        x="date",
        y=["Buy & hold", "Crossover"],
        template="plotly_dark",
        title="Drawdown from previous peak",
        labels={"value": "Drawdown", "date": "", "variable": ""},
    ).update_traces(stackgroup=None, fill="tozeroy").update_yaxes(tickformat=".0%")
    return
