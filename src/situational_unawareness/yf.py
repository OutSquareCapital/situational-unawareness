"""Re-exports of yfinance to fix return type and typing issues."""

import yfinance  # pyright: ignore[reportMissingTypeStubs]
from pyochain.decorators import Into

download = Into(option)(yfinance.download)  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType, reportUnknownMemberType]
