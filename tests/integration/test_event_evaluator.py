"""EventEvaluator.run_test end to end: synthetic clip + annotator CSV, fake event model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.evaluation.event_evaluation import EventEvaluator
from tests.helpers import pipeline_config


def test_event_evaluator_on_a_synthetic_clip(
    tmp_path: Path, synthetic_video: Callable[..., Path]
) -> None:
    video = synthetic_video(n_frames=10)  # 10 fps: a 0.1 s tolerance is 1 frame
    lines = ["frame,x,y,event", *(f"{i},,," for i in range(10))]
    lines[1 + 1] = "1,10,10,serve"
    lines[1 + 6] = "6,,,bounce"
    video.with_suffix(".csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # serve 1 frame late (TP), bounce called a hit (FN + FP)
    config = pipeline_config(
        [("tests.fakes.FakeEventModel", {"events": {2: "serve", 6: "hit"}})],
        evaluation={"tolerance_s": 0.1},
    )

    rows = {row["Video"]: row for row in EventEvaluator(config, tmp_path).run_test()}

    clip = rows["clip.mp4"]
    assert (clip["GT"], clip["TP"], clip["FP"], clip["FN"]) == (2, 1, 1, 1)
    assert clip["Serve F1"] == 1.0
    assert clip["Bounce F1"] == 0.0
    assert clip["Hit F1"] == 0.0
    assert clip["Timing error (ms)"] == pytest.approx(100.0)
    assert rows["TOTAL"]["F1-Score"] == pytest.approx(0.5)


def test_events_survive_the_pipeline_json(
    tmp_path: Path, synthetic_video: Callable[..., Path]
) -> None:
    """The event written by a model reaches the evaluator through ``to_dict``."""
    video = synthetic_video(n_frames=3)
    video.with_suffix(".csv").write_text("frame,x,y,event\n0,,,\n1,,,hit\n2,,,\n", encoding="utf-8")
    config = pipeline_config([("tests.fakes.FakeEventModel", {"events": {1: "hit"}})])

    rows = EventEvaluator(config, tmp_path).run_test()
    assert rows[0]["F1-Score"] == 1.0
