from dataclasses import dataclass
from pathlib import Path
from typing import Self

import polars as pl
import yfinance as yf  # pyright: ignore[reportMissingTypeStubs]

from . import stats
from .cols import Cols

PARQUET = ".parquet"
DATA = Path("data")
RAW = DATA.joinpath("raw")
CLEAN = DATA.joinpath("clean")

RAW.mkdir(parents=True, exist_ok=True)
CLEAN.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class Ticker:
    """Represents a ticker and its associated data paths."""

    name: str
    raw: Path
    clean: Path

    @classmethod
    def from_name(cls, name: str) -> Self:
        """Creates a Ticker instance from a ticker name.

        Args:
            name (str): The ticker name.

        Returns:
                Self: A Ticker instance with the raw and clean paths set.
        """
        raw = RAW.joinpath(name).with_suffix(PARQUET)
        clean = CLEAN.joinpath(name).with_suffix(PARQUET)
        return cls(name, raw, clean)

    def scan(self, raw: bool = False) -> pl.LazyFrame:
        path = self.raw if raw else self.clean
        return pl.scan_parquet(path)

    def download(self) -> Result[Self, ValueError]:
        match yf.download(self.name, period="max"):  # pyright: ignore[reportUnknownMemberType]
            case None:
                msg = f"Failed to download data for {self.name}"
                return Err(ValueError(msg))
            case data:
                pl.from_pandas(data, include_index=True).write_parquet(self.raw)
                return Ok(self)

    def cleaned(self) -> pl.LazyFrame:
        return pl.scan_parquet(self.raw).pipe(self.normalize)

    def normalize(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        prefix = "('"
        suffix = f"', '{self.name}')"
        return (
            lf
            .select(
                pl.col("Date").name.to_lowercase(),
                pl
                .all()
                .exclude("Date")
                .name.replace(suffix, "", literal=True)
                .name.replace(prefix, "", literal=True)
                .name.to_lowercase(),
            )
            .with_columns(pl.lit(self.name).alias(Cols.Ticker))
            .cast({
                Cols.Date: pl.Date,
                pl.selectors.float(): pl.Float32,
                "volume": pl.UInt64(),
            })
        )


def all_data(*tickers: str) -> pl.LazyFrame:
    """Returns a lazy frame with all tickers' data concatenated together."""
    return (
        iterator
        .from_iter(tickers)
        .map(Ticker.from_name)
        .map(Ticker.scan)
        .map(
            lambda lf: lf.with_columns(
                stats.get_returns(Cols.Close.col()),
                stats.vol_target_returns().alias(Cols.LogReturnAdjusted),
            )
        )
        .collect(pl.concat)
    )
