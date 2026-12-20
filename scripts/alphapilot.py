import json
import sys
from urllib.request import urlopen

import polars as pl
from pyochain import Iter, Seq

from situational_unawareness import CLEAN, PARQUET, Cols

URL = "https://data.alphapilot.tech"
PRICES = Seq("open", "high", "low", "close")
HOURLY = CLEAN.joinpath("1h")

HOURLY.mkdir(parents=True, exist_ok=True)


def periods(interval: str) -> list[str]:
    with urlopen(f"{URL}/index.json") as response:
        return json.load(response)["series"][f"kline/{interval}/us"]["periods"]


def splits(ticker: str) -> pl.LazyFrame:
    return (
        pl.scan_parquet(f"{URL}/splits/us{PARQUET}")
        .filter(pl.col("symbol").eq(ticker))
        .sort("date")
        .select(
            pl.col("date").cast(pl.Datetime("us")).alias(Cols.Date),
            pl.col("numerator")
            .truediv(pl.col("denominator"))
            .cum_prod(reverse=True)
            .alias("ratio"),
        )
    )


def download(ticker: str, interval: str) -> pl.LazyFrame:
    ratio = pl.col("ratio").fill_null(1)
    return (
        pl.scan_parquet(
            Iter(periods(interval))
            .map(lambda p: f"{URL}/kline/{interval}/us/{p}{PARQUET}")
            .collect(list)
        )
        .filter(pl.col("coin").eq(ticker))
        .select(pl.col("datetime").alias(Cols.Date), *PRICES, "volume")
        .sort(Cols.Date)
        .join_asof(
            splits(ticker), on=Cols.Date, strategy="forward", allow_exact_matches=False
        )
        .with_columns(
            pl.col(*PRICES).truediv(ratio),
            pl.col("volume").mul(ratio).round(),
            pl.lit(ticker).alias(Cols.Ticker),
        )
        .drop("ratio")
        .cast({pl.selectors.float(): pl.Float32, "volume": pl.UInt64})
    )


def main(ticker: str = "SPY") -> None:
    (
        download(ticker, "1d")
        .with_columns(Cols.Date.col().cast(pl.Date))
        .sink_parquet(CLEAN.joinpath(ticker).with_suffix(PARQUET))
    )
    download(ticker, "1h").sink_parquet(HOURLY.joinpath(ticker).with_suffix(PARQUET))


if __name__ == "__main__":
    main(*sys.argv[1:])
