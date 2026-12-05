@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Moving average crossover

    **Rule:** long while the fast simple moving average (SMA) of the close is above the
    slow SMA, cash otherwise. It runs on the tickers ticked above, and the benchmark is
    buy-and-hold (`equity` and `dd` above).

    **Timing:** same convention as above: yesterday's signal times today's log return.
    The strategy is in cash until the slow SMA has enough data. Each position change
    costs `cost` (in bps).
    """)
    return


@app.cell(hide_code=True)
def _(Cols, df: pl.DataFrame):
    _tickers = df[Cols.Ticker].unique().sort().to_list()

    ma_ticker = mo.ui.dropdown(
        _tickers, value="SPY" if "SPY" in _tickers else _tickers[0], label="Ticker"
    )
    ma_fast = mo.ui.slider(5, 100, value=50, step=5, label="Fast SMA (days)")
    ma_slow = mo.ui.slider(50, 300, value=200, step=10, label="Slow SMA (days)")
    ma_cost_bps = mo.ui.number(0, 50, value=5, label="Cost per trade (bps)")

    mo.hstack([ma_ticker, ma_fast, ma_slow, ma_cost_bps], justify="start")
    return ma_cost_bps, ma_fast, ma_slow, ma_ticker


@app.cell
def _(Cols, log_equity_dd):
    def ma_crossover(
        df: pl.DataFrame, fast: int = 50, slow: int = 200, cost_bps: float = 0.0
    ) -> pl.DataFrame:
        """Adds the SMAs, the position (1 = long, 0 = cash), trades, and the
        strategy's log return, log equity and drawdown."""
        close = Cols.Close.col()
        position = pl.col("position")
        return (
            df.with_columns(
                close.rolling_mean(fast).over(Cols.Ticker).alias("fast_ma"),
                close.rolling_mean(slow).over(Cols.Ticker).alias("slow_ma"),
            )
            .with_columns(
                pl.col("fast_ma")
                .gt(pl.col("slow_ma"))
                .cast(pl.Float32)
                .shift(1)
                .over(Cols.Ticker)
                .fill_null(0)
                .alias("position")
            )
            .with_columns(
                position.diff().abs().fill_null(position).over(Cols.Ticker).alias("trade")
            )
            .with_columns(
                position.mul(Cols.LogReturn.col())
                .sub(pl.col("trade").mul(cost_bps / 10_000))
                .alias("strat_return")
            )
            .with_columns(
                pl.col("strat_return").cum_sum().over(Cols.Ticker).alias("strat_equity")
            )
            .with_columns(
                pl.col("strat_equity").pipe(log_equity_dd).over(Cols.Ticker).alias("strat_dd")
            )
        )

    def ma_summary(results: pl.DataFrame) -> pl.DataFrame:
        """One row per ticker: the strategy (strat_*) against buy-and-hold (bench_*)."""

        def stats(prefix: str, returns: str, dd: str) -> tuple[pl.Expr, ...]:
            r = pl.col(returns)
            return (
                r.sum().exp().sub(1).alias(f"{prefix}_total_return"),
                r.mean().mul(16**2).exp().sub(1).alias(f"{prefix}_cagr"),
                r.std().mul(16).alias(f"{prefix}_vol"),
                r.mean().truediv(r.std()).mul(16).alias(f"{prefix}_sharpe"),
                pl.col(dd).min().alias(f"{prefix}_max_dd"),
            )

        return (
            results.group_by(Cols.Ticker)
            .agg(
                Cols.Date.col().min().alias("start"),
                Cols.Date.col().max().alias("end"),
                *stats("strat", "strat_return", "strat_dd"),
                *stats("bench", Cols.LogReturn, "dd"),
                pl.col("position").mean().alias("time_in_market"),
                pl.col("trade").sum().cast(pl.UInt32).alias("trades"),
            )
            .with_columns(pl.selectors.float().cast(pl.Float64).round(3))
            .sort(Cols.Ticker)
        )

    return ma_crossover, ma_summary


@app.cell
def _(df: pl.DataFrame, ma_cost_bps, ma_crossover, ma_fast, ma_slow, ma_summary):
    mo.stop(
        ma_fast.value >= ma_slow.value,
        mo.md("**The fast SMA must be shorter than the slow SMA.**"),
    )
    ma_results = df.pipe(ma_crossover, ma_fast.value, ma_slow.value, ma_cost_bps.value)
    ma_summary(ma_results)
    return (ma_results,)


@app.cell(hide_code=True)
def _(Cols, ma_results: pl.DataFrame, ma_ticker):
    ma_selected = ma_results.filter(Cols.Ticker.col() == ma_ticker.value)

    def _add_trades(fig, name: str, held: int, color: str, symbol: str) -> None:
        """Mark the closes where the signal flips: the trade happens at that close."""
        trades = ma_selected.filter(
            pl.col("trade").shift(-1) > 0, pl.col("position").shift(-1) == held
        )
        fig.add_scatter(
            x=trades[Cols.Date],
            y=trades[Cols.Close],
            mode="markers",
            name=name,
            marker={"color": color, "symbol": symbol, "size": 9},
        )

    _fig = px.line(
        ma_selected.select(
            Cols.Date,
            Cols.Close.col().alias("Close"),
            pl.col("fast_ma").alias("Fast SMA"),
            pl.col("slow_ma").alias("Slow SMA"),
        ),
        x=Cols.Date,
        y=["Close", "Fast SMA", "Slow SMA"],
        log_y=True,
        template="plotly_dark",
        title=f"{ma_ticker.value} price, moving averages and trades",
    )
    _add_trades(_fig, "Buy", 1, "lime", "triangle-up")
    _add_trades(_fig, "Sell", 0, "red", "triangle-down")
    _fig
    return (ma_selected,)


@app.cell(hide_code=True)
def _(Cols, ma_selected: pl.DataFrame, ma_ticker):
    px.line(
        ma_selected.select(
            Cols.Date,
            pl.col("strat_equity").alias("Crossover"),
            pl.col("equity").alias("Buy & hold"),
        ),
        x=Cols.Date,
        y=["Crossover", "Buy & hold"],
        template="plotly_dark",
        title=f"{ma_ticker.value} log equity: crossover vs buy & hold",
    )
    return


@app.cell(hide_code=True)
def _(Cols, ma_selected: pl.DataFrame, ma_ticker):
    px.line(
        ma_selected.select(
            Cols.Date,
            pl.col("strat_dd").alias("Crossover"),
            pl.col("dd").alias("Buy & hold"),
        ),
        x=Cols.Date,
        y=["Crossover", "Buy & hold"],
        template="plotly_dark",
        title=f"{ma_ticker.value} drawdowns: crossover vs buy & hold",
    )
    return
