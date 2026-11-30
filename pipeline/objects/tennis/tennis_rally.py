from dataclasses import dataclass
from typing import Self


@dataclass
class TennisRally:
    """One rally: from its first event to its last (written by ``TennisEventStat``)."""

    start_frame: int
    end_frame: int
    shots: int  # serves + hits

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        return cls(
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            shots=int(data["shots"]),
        )

    def to_dict(self) -> dict:
        return {
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "shots": int(self.shots),
        }
