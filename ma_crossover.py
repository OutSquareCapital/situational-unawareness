import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup:
    from dataclasses import dataclass
    from collections.abc import Sequence
    from pathlib import Path
    from typing import Self
    from enum import StrEnum, auto
    import os
    import marimo as mo
    import plotly.express as px
    import polars as pl
    import yfinance as yf
    from pyochain import Iter, Seq, Dict
    from pyochain.abc import PyoIterator


@app.cell
def _():
    PARQUET = ".parquet"
    DATA = Path("data")
    RAW = DATA.joinpath("raw")
    CLEAN = DATA.joinpath("clean")

    class Cols(StrEnum):
        Date = auto()
        Close = auto()
        Ticker = auto()
        LogReturn = auto()

        def col(self) -> pl.Expr:
            return pl.col(self.value)

    @dataclass(slots=True)
    class Ticker:
        name: str
        raw: Path
        clean: Path

        @classmethod
        def from_name(cls, name: str) -> Self:
            raw = RAW.joinpath(name).with_suffix(PARQUET)
            clean = CLEAN.joinpath(name).with_suffix(PARQUET)
            return cls(name, raw, clean)

        def download(self) -> Self:
            data = yf.download(self.name, period="max")
            pl.from_pandas(data, include_index=True).write_parquet(self.raw)
            return self

        def cleaned(self) -> pl.LazyFrame:
            prefix = "('"
            suffix = f"', '{self.name}')"
            return (
                pl.scan_parquet(self.raw)
                .select(
                    pl.col("Date").name.to_lowercase(),
                    pl.all()
                    .exclude("Date")
                    .name.replace(suffix, "", literal=True)
                    .name.replace(prefix, "", literal=True)
                    .name.to_lowercase(),
                )
                .with_columns(pl.lit(self.name).alias(Cols.Ticker))
                .cast(
                    {
                        Cols.Date: pl.Date,
                        pl.selectors.float(): pl.Float32,
                        "volume": pl.UInt64(),
                    }
                )
            )

    def get_all_names(folder: Path = CLEAN) -> PyoIterator[str]:
        return Iter(folder.glob(f"*{PARQUET}")).map(lambda p: p.stem)

    return Cols, Ticker, get_all_names


@app.cell
def _():
    tickers = mo.ui.text(label="Ajouter des tickers", full_width=True)

    button = mo.ui.run_button(label="Télécharger", kind="success")
    return button, tickers


@app.cell(hide_code=True)
def _(button, selection, tickers):
    _boxes = Iter(selection.elements.values()).collect(Seq)
    mo.callout(
        mo.vstack(
            [
                mo.md("## Données de marché"),
                mo.hstack([tickers, button], widths=[4, 1], align="end"),
                mo.md(f"**{_boxes.len()} tickers disponibles**"),
                mo.hstack(_boxes, wrap=True, justify="start"),
            ],
            gap=1,
        )
    )
    return


@app.cell(hide_code=True)
def _(Ticker, button, get_all_names, tickers):
    if button.value:
        (
            Iter(tickers.value.upper().split())
            .map(Ticker.from_name)
            .map(Ticker.download)
            .for_each(lambda t: t.cleaned().sink_parquet(t.clean))
        )

    selection = (
        get_all_names()
        .map(lambda n: (n, mo.ui.checkbox(label=n)))
        .collect(Dict)
        .pipe(mo.ui.dictionary)
    )
    return (selection,)


@app.cell
def _(Cols, Ticker, selection):
    mo.stop(
        not any(selection.value.values()),
        mo.md("Coche au moins un ticker."),
    )
    WINDOWS = Seq((4, 8, 16, 32, 64, 128, 256))

    def strat_cols() -> Sequence[pl.Expr]:
        return (
            WINDOWS.iter()
            .map(
                lambda w: Cols.LogReturn.col().rolling_sum(w).pipe(long_short)
            )
            .reduce(pl.Expr.add)
            .truediv(WINDOWS.len())
            .shift(1)
            .mul(2)
            .mul(Cols.LogReturn)
            .over(Cols.Ticker)
            .cast(pl.Float32)
            .alias(Cols.LogReturn),
            Cols.Ticker.col().add("_strat"),
        )

    def long_short(c: pl.Expr) -> pl.Expr:
        return c.gt(0).cast(pl.Int8).mul(2).sub(1)

    def long_only(c: pl.Expr) -> pl.Expr:
        return c.gt(0).cast(pl.UInt8)

    def get_data():
        return (
            Iter(selection.value)
            .filter(selection.value.get)
            .map(Ticker.from_name)
            .map(lambda t: pl.scan_parquet(t.clean))
            .collect(pl.concat)
            .with_columns(
                Cols.Close.col()
                .log()
                .diff()
                .over(Cols.Ticker)
                .alias(Cols.LogReturn)
            )
            .select(*Cols)
        )

    def log_equity_dd(expr: pl.Expr):
        return expr.sub(expr.cum_max()).exp().sub(1)

    df: pl.DataFrame = (
        get_data()
        .drop_nulls()
        .with_columns(
            Cols.LogReturn.col().cum_sum().over(Cols.Ticker).alias("equity"),
            Cols.LogReturn.col()
            .rolling_sum(252)
            .over(Cols.Ticker)
            .alias("roc"),
        )
        .with_columns(
            pl.col("equity")
            .pipe(log_equity_dd)
            .over(Cols.Ticker)
            .alias("dd"),
            Cols.LogReturn.col()
            .exp()
            .cum_prod()
            .mul(100)
            .sub(1)
            .over(Cols.Ticker)
            .alias("pct_equity"),
        )
        .collect()
    )

    df.group_by(Cols.Ticker).agg(
        Cols.LogReturn.col()
        .mean()
        .truediv(Cols.LogReturn.col().std())
        .mul(16)
        .round(2)
        .alias("rar"),
    ).sort("rar", descending=True)
    return df, log_equity_dd


@app.cell
def _(Cols, df: pl.DataFrame):
    px.line(
        df,
        x=Cols.Date,
        y="equity",
        color=Cols.Ticker,
        template="plotly_dark",
        title="Log equity",
    )
    return


@app.cell
def _(Cols, df: pl.DataFrame):
    px.line(
        df,
        x=Cols.Date,
        y="pct_equity",
        color=Cols.Ticker,
        template="plotly_dark",
        title="Returns by percentage",
        log_y=True,
    )
    return


@app.cell(hide_code=True)
def _(df: pl.DataFrame):
    px.line(
        df,
        x="date",
        y="roc",
        color="ticker",
        template="plotly_dark",
        title="Rolling returns",
    )
    return


@app.cell
def _(Cols, df: pl.DataFrame):
    px.line(
        df,
        x=Cols.Date,
        y="dd",
        color=Cols.Ticker,
        template="plotly_dark",
        title="Drawdowns",
    )
    return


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


if __name__ == "__main__":
    app.run()
