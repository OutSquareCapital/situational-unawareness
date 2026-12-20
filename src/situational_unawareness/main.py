from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Self

import polars as pl
import yfinance as yf

PARQUET = ".parquet"
DATA = Path("data")
RAW = DATA.joinpath("raw")
CLEAN = DATA.joinpath("clean")

RAW.mkdir(parents=True, exist_ok=True)
CLEAN.mkdir(parents=True, exist_ok=True)


class PolarsEnum(StrEnum):
    def col(self) -> pl.Expr:
        return pl.col(self.value)


class Cols(PolarsEnum):
    Date = auto()
    Open = auto()
    Close = auto()
    Ticker = auto()
    LogReturn = auto()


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

    def scan(self, raw: bool = False) -> pl.LazyFrame:
        path = self.raw if raw else self.clean
        return pl.scan_parquet(path)

    def download(self) -> Self:
        data = yf.download(self.name, period="max")
        if data is None:
            raise ValueError(f"Failed to download data for {self.name}")
        pl.from_pandas(data, include_index=True).write_parquet(self.raw)
        return self

    def cleaned(self) -> pl.LazyFrame:
        return self.normalize(pl.scan_parquet(self.raw))

    def normalize(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        prefix = "('"
        suffix = f"', '{self.name}')"
        return (
            lf.select(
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
