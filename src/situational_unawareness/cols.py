from enum import StrEnum, auto

import polars as pl


class PolarsEnum(StrEnum):
    def col(self) -> pl.Expr:
        return pl.col(self.value)


class Cols(PolarsEnum):
    Date = auto()
    Open = auto()
    Close = auto()
    Ticker = auto()
    LogReturn = auto()
    LogReturnAdjusted = auto()
