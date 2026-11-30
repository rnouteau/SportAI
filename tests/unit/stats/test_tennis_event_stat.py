"""TennisEventStat on a synthetic rally: serve, bounce, hit, bounce, hit."""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.objects.position import CourtPosition
from pipeline.objects.tennis.tennis_analysis import TennisAnalysis
from pipeline.objects.tennis.tennis_ball import TennisBall
from pipeline.objects.tennis.tennis_event import TennisEvent
from pipeline.objects.tennis.tennis_frame import TennisFrame
from pipeline.objects.tennis.tennis_homography import TennisHomography
from pipeline.objects.tennis.tennis_player import TennisPlayer
from pipeline.objects.tennis.tennis_player_at_frame import TennisPlayerAtFrame
from pipeline.objects.tennis.tennis_rally import TennisRally
from pipeline.stats.tennis.tennis_event_stat import EventConfig, TennisEventStat, rally_groups
from tests.fakes import IDENTITY

FPS = 50.0
NEAR_BOX = [600.0, 450.0, 680.0, 620.0]  # 170 px high, bottom of the image
FAR_BOX = [720.0, 100.0, 770.0, 180.0]  # 80 px high, top of the image

# (frames, velocity in pixels per frame) from (640, 280): the toss falls slowly, the near
# player serves at 20, bounce on the far side at 40, far player hits at 60, bounce on the
# near side at 100 (the ball slows down towards the near player), near player hits at 115.
SEGMENTS = [
    (20, (0, 1)),
    (20, (3, -3)),
    (20, (0.5, -8)),
    (40, (-3, 8)),
    (15, (-1, 1)),
    (25, (2, -10)),
]
EXPECTED = [(20, "serve"), (40, "bounce"), (60, "hit"), (100, "bounce"), (115, "hit")]


def rally_positions() -> list[list[float]]:
    position = np.array([640.0, 280.0])
    positions = [position.tolist()]
    for frames, velocity in SEGMENTS:
        for _ in range(frames):
            position = position + np.asarray(velocity)
            positions.append(position.tolist())
    return positions


def make_rally(positions: list[list[float] | None] | None = None) -> TennisAnalysis:
    balls = rally_positions() if positions is None else positions
    frames = []
    for i, ball in enumerate(balls):
        frame = TennisFrame(
            id=i,
            players=[
                TennisPlayerAtFrame(bbox=NEAR_BOX, player_id=1, side="near"),
                TennisPlayerAtFrame(bbox=FAR_BOX, player_id=2, side="far"),
            ],
            ball=None if ball is None else TennisBall(position=ball, confidence=0.9),
            homography=TennisHomography(matrix=IDENTITY),  # court position = image position
        )
        frames.append(frame)
    video = {"video_path": "rally.mp4", "frame_count": len(frames), "fps": FPS, "height": 720}
    return TennisAnalysis(sport="tennis", video=video, frames=frames)


def events_of(analysis: TennisAnalysis) -> list[tuple[int, str]]:
    return [(f.id, f.event.type) for f in analysis.frames if f.event is not None]


def test_the_rally_events_are_found() -> None:
    analysis = make_rally()
    TennisEventStat().run(None, analysis)  # type: ignore[arg-type]
    assert events_of(analysis) == EXPECTED


def test_hitters_and_bounce_positions() -> None:
    analysis = make_rally()
    TennisEventStat().run(None, analysis)  # type: ignore[arg-type]
    frames = analysis.frames

    assert frames[20].event == TennisEvent(type="serve", player_id=1)
    assert frames[60].event == TennisEvent(type="hit", player_id=2)
    assert frames[115].event == TennisEvent(type="hit", player_id=1)
    bounce = frames[100].event
    assert bounce is not None and bounce.player_id is None
    assert bounce.court == CourtPosition(x=pytest.approx(590.0), y=pytest.approx(400.0))


def test_events_survive_the_json() -> None:
    analysis = make_rally()
    TennisEventStat().run(None, analysis)  # type: ignore[arg-type]
    reloaded = TennisAnalysis.from_dict(analysis.to_dict())
    assert events_of(reloaded) == EXPECTED


def test_shots_and_rallies_in_final_stats() -> None:
    analysis = make_rally()
    analysis.final_stats.players = [TennisPlayer(id=1), TennisPlayer(id=2)]
    TennisEventStat().run(None, analysis)  # type: ignore[arg-type]
    final_stats = analysis.final_stats

    assert [(p.id, p.serves, p.hits) for p in final_stats.players] == [(1, 1, 1), (2, 0, 1)]
    assert final_stats.rallies == [TennisRally(start_frame=20, end_frame=115, shots=3)]


def test_rallies_are_split_by_a_quiet_time() -> None:
    assert rally_groups([10, 40, 200, 230, 500], quiet=100) == [[0, 1], [2, 3], [4]]
    assert rally_groups([], quiet=100) == []


def test_previous_events_are_replaced() -> None:
    analysis = make_rally()
    analysis.frames[3].event = TennisEvent(type="bounce")
    TennisEventStat().run(None, analysis)  # type: ignore[arg-type]
    assert analysis.frames[3].event is None


def test_no_ball_no_event() -> None:
    analysis = make_rally([None] * 50)
    TennisEventStat().run(None, analysis)  # type: ignore[arg-type]
    assert events_of(analysis) == []


def test_lateral_reversal_makes_a_hit_even_when_the_ball_goes_up() -> None:
    """A lob from the far player: the ball keeps going up the image, but goes back the
    other way left / right, which a bounce never does."""
    position = np.array([700.0, 300.0])
    positions = [position.tolist()]
    for frames, velocity in [(30, (2, -5)), (30, (-2, -2))]:  # break at 30, next to FAR_BOX
        for _ in range(frames):
            position = position + np.asarray(velocity)
            positions.append(position.tolist())
    analysis = make_rally(positions)
    TennisEventStat().run(None, analysis)  # type: ignore[arg-type]
    assert events_of(analysis) == [(30, "hit")]


def test_config_from_yaml_keys() -> None:
    config = EventConfig.from_dict({"min_kink": 0.3, "reach": "1.5", "unknown": 1})
    assert config.min_kink == 0.3
    assert config.reach == 1.5
    assert config.window_seconds == EventConfig().window_seconds
