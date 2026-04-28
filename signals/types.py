from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List

import pandas as pd


class Direction(Enum):
    CE      = "CE"       # Call Option — bullish
    PE      = "PE"       # Put Option  — bearish
    NEUTRAL = "NEUTRAL"


@dataclass
class IndicatorResult:
    name:      str
    direction: Direction
    strength:  float          # 0.0 – 1.0 confidence for this indicator
    description: str
    values:    dict = field(default_factory=dict)


@dataclass
class TradeSignal:
    timestamp:  pd.Timestamp
    spot_price: float
    direction:  Direction
    score:      float          # weighted composite 0.0 – 1.0
    indicators: List[IndicatorResult] = field(default_factory=list)
    recommendation: str = ""

    def __str__(self) -> str:  # fallback plain-text render
        lines = [
            "=" * 62,
            f"  NIFTY 50 Signal  |  {self.timestamp}",
            f"  Spot : {self.spot_price:>10,.2f}",
            f"  Signal : {self.direction.value:<8}  score={self.score:.0%}",
            f"  Action : {self.recommendation}",
            "-" * 62,
        ]
        for ind in self.indicators:
            arrow = "^" if ind.direction == Direction.CE else (
                    "v" if ind.direction == Direction.PE else "-")
            lines.append(
                f"  {arrow} {ind.name:<12} {ind.direction.value:<8} "
                f"str={ind.strength:.0%}  {ind.description}"
            )
        lines.append("=" * 62)
        return "\n".join(lines)
