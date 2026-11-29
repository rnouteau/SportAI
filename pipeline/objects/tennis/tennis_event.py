from dataclasses import dataclass
from typing import Self

from pipeline.objects.event import Event
from pipeline.objects.position import CourtPosition

SERVE, HIT, BOUNCE = "serve", "hit", "bounce"
# Same names as the annotation CSV of tools/ball_annotator; set on the frame of the contact
TENNIS_EVENTS = (SERVE, HIT, BOUNCE)


@dataclass
class TennisEvent(Event):
    player_id: int | None = None  # who hits (serve / hit): final id of final_stats.players
    court: CourtPosition | None = None  # where the ball touches the ground (bounce), metres

    def __post_init__(self) -> None:
        if self.type not in TENNIS_EVENTS:
            raise ValueError(f"event type must be one of {TENNIS_EVENTS}, got {self.type!r}")

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        event = super().from_dict(data)
        event.player_id = data.get("player_id")
        court = data.get("court")
        event.court = CourtPosition.from_dict(court) if court else None
        return event

    def to_dict(self) -> dict:
        """Keys whose value is None are left out, as for the players."""
        d = super().to_dict()
        if self.player_id is not None:
            d["player_id"] = int(self.player_id)
        if self.court is not None:
            d["court"] = self.court.to_dict()
        return d
