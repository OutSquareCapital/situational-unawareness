import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")

with app.setup:
    from typing import Final

    import marimo as mo
    import plotly.express as px
    import polars as pl

    from situational_unawareness import (
        CLEAN,
        PARQUET,
        Cols,
        Ticker,
        signals,
        stats,
        yf,
    )

    TEMPLATE: Final[str] = "plotly_dark"

    # TODO: correctly handle volume updates. Would add a lot of complexity
    def update(ticker: Ticker) -> None:
        old = ticker.scan()
        anchor: str = (
            old.select(Cols.Date.col().top_k(2).min()).collect().item()
        )
        on_anchor = Cols.Date.col().eq(anchor)
        new = (
            yf
            .download(ticker.name, start=anchor)
            .map(lambda df: pl.from_pandas(df, include_index=True))
            .unwrap()
            .lazy()
            .pipe(ticker.normalize)
        )
        ratio = (
            new
            .filter(on_anchor)
            .select(Cols.Close.col().alias("ratio"))
            .join(old.filter(on_anchor).select(Cols.Close), how="cross")
            .select(pl.col("ratio").truediv(Cols.Close.col()))
        )
        (
            pl
            .concat([
                old
                .filter(Cols.Date.col().lt(anchor))
                .join(ratio, how="cross")
                .with_columns(
                    pl.selectors.float().exclude("ratio").mul(pl.col("ratio"))
                )
                .drop("ratio"),
                new,
            ])
            .collect()
            .write_parquet(ticker.clean)
        )

    def get_all_names(folder: Path = CLEAN) -> PyoIterator[str]:
        return iterator.from_iter(folder.glob(f"*{PARQUET}")).map(
            lambda p: p.stem
        )


@app.cell
def _():
    tickers: mo.ui.text = mo.ui.text(label="Add tickers", full_width=True)

    button: mo.ui.run_button = mo.ui.run_button(
        label="Download", kind="success"
    )
    refresh: mo.ui.run_button = mo.ui.run_button(label="Refresh prices")
    get_slots, set_slots = mo.state(
        pl.DataFrame(schema={Cols.Ticker: pl.String, "weight": pl.Float64})
    )
    get_portfolios, set_portfolios = mo.state(
        pl.DataFrame(
            schema={
                "portfolio": pl.String,
                Cols.Ticker: pl.String,
                "weight": pl.Float64,
            }
        )
    )
    return (
        button,
        get_portfolios,
        get_slots,
        refresh,
        set_portfolios,
        set_slots,
        tickers,
    )


@app.cell
def _(get_slots):
    slots: mo.ui.array = mo.ui.array(
        iterator
        .from_iter(get_slots().iter_rows())
        .map_star(
            lambda t, w: mo.ui.dictionary({
                Cols.Ticker: mo.ui.dropdown(
                    options=get_all_names().collect(list),
                    value=t,
                    searchable=True,
                ),
                "weight": mo.ui.slider(
                    start=0,
                    stop=100,
                    step=1,
                    value=w,
                    show_value=True,
                    include_input=True,
                ),
            })
        )
        .collect(Seq)
    )
    return (slots,)


@app.cell
def _(set_portfolios, set_slots, slots: mo.ui.array):
    current = pl.DataFrame(
        slots.value, schema={Cols.Ticker: pl.String, "weight": pl.Float64}
    )
    filled = current.filter(
        Cols.Ticker.col().is_not_null(), pl.col("weight").gt(0)
    )
    total: float = filled.select(pl.col("weight").sum()).item()
    name = (
        iterator
        .from_iter(filled.iter_rows())
        .map_star(lambda t, w: t if w == 100 else f"{t} {w:g}")
        .join(" / ")
    )
    new_slot = mo.ui.button(
        label="Add Ticker",
        on_click=lambda _: set_slots(pl.concat([current, current.clear(1)])),
    )
    remove_slots = mo.ui.array(
        Range(current.height)
        .iter()
        .map(
            lambda i: mo.ui.button(
                label="✕",
                kind="danger",
                on_click=lambda _: set_slots(
                    current
                    .with_row_index()
                    .filter(pl.col("index").ne(i))
                    .drop("index")
                ),
            )
        )
        .collect(list)
    )
    add_button = mo.ui.button(
        label="Add",
        kind="success",
        disabled=total != 100,
        on_click=lambda _: set_portfolios(
            lambda df: pl.concat([
                df,
                filled.select(pl.lit(name).alias("portfolio"), pl.all()),
            ])
        ),
    )
    return add_button, name, new_slot, remove_slots, total


@app.cell
def _(get_portfolios):
    portfolio_names: Seq[str] = Seq(
        get_portfolios()
        .select(pl.col("portfolio").unique(maintain_order=True))
        .to_series()
    )
    return (portfolio_names,)


@app.cell
def _(portfolio_names: Seq[str], set_portfolios):
    remove_portfolios = (
        portfolio_names
        .iter()
        .map(
            lambda n: mo.ui.button(
                label="✕",
                kind="danger",
                on_click=lambda _: set_portfolios(
                    lambda df: df.filter(pl.col("portfolio").ne(n))
                ),
            )
        )
        .collect(Seq)
        .pipe(mo.ui.array)
    )
    return (remove_portfolios,)


@app.cell(hide_code=True)
def _(
    add_button,
    button: mo.ui.run_button,
    name,
    new_slot,
    portfolio_names: Seq[str],
    refresh: mo.ui.run_button,
    remove_portfolios,
    remove_slots,
    slots: mo.ui.array,
    tickers: mo.ui.text,
    total: float,
):
    mo.callout(
        mo.vstack(
            [
                mo.md("## Market data"),
                mo.hstack(
                    [tickers, button, refresh], widths=[4, 1, 1], align="end"
                ),
                mo.md("## Add portfolio"),
                mo.vstack(
                    iterator
                    .from_iter(slots.elements)
                    .zip(remove_slots.elements)
                    .map_star(
                        lambda s, r: mo.hstack(
                            [s[Cols.Ticker], s["weight"], r],
                            justify="start",
                            align="end",
                        )
                    )
                    .collect(list)
                ),
                new_slot,
                mo.hstack(
                    [
                        mo.md(
                            iterator
                            .of(name, f"Total: {total:g} %")
                            .filter()
                            .join(" · ")
                        ),
                        add_button,
                    ],
                    justify="start",
                    align="center",
                ),
                mo.md("## Portfolios"),
                mo.vstack(
                    iterator
                    .from_iter(portfolio_names)
                    .zip(remove_portfolios.elements)
                    .map_star(
                        lambda n, r: mo.hstack(
                            [mo.md(n), r], justify="start", align="center"
                        )
                    )
                    .collect(list)
                ),
            ],
            gap=1,
        )
    )


@app.cell(hide_code=True)
def _(button: mo.ui.run_button, tickers: mo.ui.text):
    if button.value:
        (
            iterator
            .from_iter(tickers.value.upper().split())
            .map(Ticker.from_name)
            .map(Ticker.download)
            .for_each(lambda t: t.cleaned().sink_parquet(t.clean))
        )


@app.cell
def _(get_portfolios, refresh: mo.ui.run_button):
    if refresh.value:
        get_all_names().map(Ticker.from_name).for_each(Ticker.update)
    mo.stop(
        get_portfolios().is_empty(),
        mo.md("Add at least one portfolio."),
    )

    def all_data() -> pl.LazyFrame:
        return (
            get_portfolios()
            .select(Cols.Ticker.col().unique())
            .pipe(lambda df: iterator.from_iter(df.to_series()))
            .map(Ticker.from_name)
            .map(Ticker.scan)
            .map(
                lambda lf: lf.with_columns(
                    Cols.Close.col().log().diff().alias(Cols.LogReturn),
                    stats.vol_target_returns().alias(Cols.LogReturnAdjusted),
                )
            )
            .collect(pl.concat)
        )

    def portfolios() -> pl.LazyFrame:
        return (
            all_data()
            .select(*Cols)
            .drop_nulls()
            .join(get_portfolios().lazy(), on=Cols.Ticker)
            .group_by(Cols.Date, "portfolio")
            .agg(
                pl
                .col("weight")
                .mul(Cols.LogReturn.col().exp())
                .sum()
                .truediv(pl.col("weight").sum())
                .log()
                .cast(pl.Float32)
                .alias(Cols.LogReturn),
            )
            .sort(Cols.Date)
            .rename({"portfolio": Cols.Ticker})
            .filter(
                Cols.Date.col().ge(
                    Cols.Date.col().min().over(Cols.Ticker).max()
                )
            )
            .with_columns(
                Cols.LogReturn
                .col()
                .cum_sum()
                .over(Cols.Ticker)
                .alias("equity"),
                Cols.LogReturn
                .col()
                .exp()
                .cum_prod()
                .mul(100)
                .over(Cols.Ticker)
                .alias("pct_equity"),
                Cols.LogReturn
                .col()
                .rolling_sum(252)
                .over(Cols.Ticker)
                .alias("roc"),
            )
            .with_columns(
                pl
                .col("equity")
                .pipe(_log_equity_dd)
                .over(Cols.Ticker)
                .alias("dd"),
            )
        )

    def _log_equity_dd(expr: pl.Expr) -> pl.Expr:
        return expr.sub(expr.cum_max()).exp().sub(1).mul(100)

    df: pl.DataFrame = portfolios().collect()

    grouped: pl.DataFrame = (
        df
        .lazy()
        .group_by(Cols.Ticker)
        .agg(
            Cols.LogReturn
            .col()
            .mean()
            .truediv(Cols.LogReturn.col().std())
            .mul(16)
            .round(2)
            .alias("rar"),
        )
        .sort("rar", descending=True)
        .collect()
    )
    return all_data, df, grouped


@app.cell
def _(grouped: pl.DataFrame):
    px.bar(
        grouped,
        y="rar",
        x=Cols.Ticker,
        color=Cols.Ticker,
        title="Risk adjusted returns",
        template=TEMPLATE,
    )


@app.cell
def _(df: pl.DataFrame):
    px.line(
        df,
        x=Cols.Date,
        y="equity",
        color=Cols.Ticker,
        template=TEMPLATE,
        title="Log equity",
    )


@app.cell
def _(df: pl.DataFrame):
    px.line(
        df,
        x=Cols.Date,
        y="pct_equity",
        color=Cols.Ticker,
        template=TEMPLATE,
        title="Returns by percentage",
        log_y=True,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""

    """)


@app.cell(hide_code=True)
def _(df: pl.DataFrame):
    px.line(
        df,
        x=Cols.Date,
        y="roc",
        color=Cols.Ticker,
        template=TEMPLATE,
        title="Rolling returns",
    )


@app.cell
def _(df: pl.DataFrame):
    px.line(
        df,
        x=Cols.Date,
        y="dd",
        color=Cols.Ticker,
        template=TEMPLATE,
        title="Drawdowns",
    )


@app.cell
def _(all_data):
    def rolling_z_score(
        expr: pl.Expr, window_size: int, min_samples: int | None = None
    ) -> pl.Expr:
        mean_expr = expr.rolling_mean(window_size, min_samples=min_samples)
        std_expr = expr.rolling_std(window_size, min_samples=min_samples)
        return expr.sub(mean_expr).truediv(std_expr)

    res: pl.DataFrame = (
        all_data()
        .with_columns(
            Cols.Close
            .col()
            .log()
            .pipe(rolling_z_score, 25)
            .mul(-1)
            .lt(-1)
            .mul(signals.roc_long_short(64).clip(-1, 0))
            .over(Cols.Ticker)
            .alias("signal")
        )
        .with_columns(
            pl
            .col("signal")
            .shift(1)
            .mul(Cols.LogReturn)
            .over(Cols.Ticker)
            .alias("signal_returns")
        )
        .with_columns(
            pl
            .col("signal_returns")
            .rolling_mean(250)
            .truediv(pl.col("signal_returns").rolling_std(250))
            .over(Cols.Ticker)
            .alias("rar"),
            pl
            .col("signal_returns")
            .cum_sum()
            .over(Cols.Ticker)
            .alias("equity"),
        )
        .drop_nulls()
        .collect()
    )
    res
    return (res,)


@app.cell
def _(res: pl.DataFrame):
    px.line(
        res,
        x=Cols.Date,
        y=["signal", "equity", "rar"],
        template=TEMPLATE,
    )


if __name__ == "__main__":
    app.run()
