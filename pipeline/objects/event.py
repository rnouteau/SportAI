from dataclasses import dataclass
from typing import Self


@dataclass
class Event:
    """Something that happens to the ball on one frame (the frame holding it)."""

    type: str
    confidence: float | None = None

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        return cls(type=data["type"], confidence=data.get("confidence"))

    def to_dict(self) -> dict:
        d: dict = {"type": self.type}
        if self.confidence is not None:
            d["confidence"] = float(self.confidence)
        return d
