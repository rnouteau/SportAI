"""scripts/plot_ball_events.py: the debug plot of the ball and its events is written."""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.objects.tennis.tennis_ball import TennisBall
from pipeline.objects.tennis.tennis_event import TennisEvent
from pipeline.objects.tennis.tennis_player_at_frame import TennisPlayerAtFrame
from tests.helpers import make_tennis_analysis

pytest.importorskip("matplotlib")
from scripts.plot_ball_events import plot  # noqa: E402


def test_plot_writes_a_png(tmp_path: Path) -> None:
    analysis = make_tennis_analysis(n_frames=20, fps=50.0)
    for frame in analysis.frames:
        frame.ball = TennisBall(position=[100.0 + frame.id, 200.0 - frame.id])
        frame.players = [TennisPlayerAtFrame(bbox=[0.0, 0.0, 10.0, 30.0], player_id=1)]
    analysis.frames[5].event = TennisEvent(type="hit", player_id=1)
    output = tmp_path / "events.png"

    plot(analysis, [(6, "hit"), (12, "bounce")], output)

    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
