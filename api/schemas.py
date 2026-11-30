"""Shapes of the API responses (Pydantic). The frontend types are generated from them
(``npx openapi-typescript http://localhost:8000/openapi.json -o src/api/types.ts``)."""

from typing import Literal

from pydantic import BaseModel


class PlayerSummary(BaseModel):
    id: int
    name: str | None = None
    distance_m: float | None = None
    mean_speed_kmh: float | None = None
    max_speed_kmh: float | None = None
    serves: int | None = None  # None when the events were not detected
    hits: int | None = None
    heatmap_url: str | None = None  # None when the heatmap was not rendered


class EventSummary(BaseModel):
    frame: int
    time_s: float  # frame / fps, to seek the video
    type: Literal["serve", "hit", "bounce"]
    player_id: int | None = None  # the hitter (serve / hit)
    court_x: float | None = None  # where a bounce touched the court, metres from its centre
    court_y: float | None = None  # (y along the court, negative on the near side)


class RallySummary(BaseModel):
    start_s: float
    end_s: float
    shots: int  # serves + hits


class AnalysisSummary(BaseModel):
    id: str  # folder name under the outputs root, also used in the URLs
    video_name: str
    fps: float
    frame_count: int
    duration_s: float
    overlay_url: str | None = None  # None when the overlay was not rendered
    players: list[PlayerSummary]
    events: list[EventSummary]  # in time order, empty when the events were not detected
    rallies: list[RallySummary]
