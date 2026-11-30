from dataclasses import dataclass, field
from typing import Self

from pipeline.objects.final_stats import FinalStats
from pipeline.objects.tennis.tennis_player import TennisPlayer
from pipeline.objects.tennis.tennis_rally import TennisRally


@dataclass
class TennisFinalStats(FinalStats[TennisPlayer]):
    player_class = TennisPlayer
    rallies: list[TennisRally] = field(default_factory=list)  # TennisEventStat

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        final_stats = super().from_dict(data)
        final_stats.rallies = [TennisRally.from_dict(r) for r in data.get("rallies") or []]
        return final_stats

    def to_dict(self) -> dict:
        """``rallies`` is written only when there are some (files of older runs unchanged)."""
        d = super().to_dict()
        if self.rallies:
            d["rallies"] = [r.to_dict() for r in self.rallies]
        return d
