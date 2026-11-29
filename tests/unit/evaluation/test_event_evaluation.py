"""Event evaluator: reading the events, time matching, counts and the result row."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.evaluation.event_evaluation import (
    EventCounts,
    annotated_events,
    match_events,
    match_frames,
    predicted_events,
)


def test_annotated_events_from_the_annotator_csv() -> None:
    gt = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3],
            "x": [1.0, None, None, 4.0],
            "y": [1.0, None, None, 4.0],
            "event": ["serve", None, "", " Bounce "],
        }
    )
    assert annotated_events(gt) == [(0, "serve"), (3, "bounce")]


def test_old_csv_without_event_column_has_no_event() -> None:
    assert annotated_events(pd.DataFrame({"frame": [0], "x": [1.0], "y": [1.0]})) == []


def test_unknown_annotated_event_is_an_error() -> None:
    gt = pd.DataFrame({"frame": [7], "x": [1.0], "y": [1.0], "event": ["net"]})
    with pytest.raises(ValueError, match="frame 7"):
        annotated_events(gt)


def test_predicted_events_from_the_pipeline_frames() -> None:
    frames = [{"id": 0}, {"id": 1, "event": {"type": "hit", "player_id": 2}}, {"id": 2}]
    assert predicted_events(frames) == [(1, "hit")]


def test_match_frames_is_one_to_one_and_closest_first() -> None:
    # 12 is 2 frames from 10 and 1 frame from 13: it goes to 13, 10 stays alone
    assert sorted(match_frames([12, 30], [10, 13], max_gap=5)) == [(12, 13)]
    assert match_frames([10, 11], [10], max_gap=5) == [(10, 10)]  # a duplicate is an FP


def test_gap_equal_to_the_tolerance_is_a_match() -> None:
    assert match_frames([15], [10], max_gap=5) == [(15, 10)]
    assert match_frames([16], [10], max_gap=5) == []


def test_tolerance_is_in_seconds() -> None:
    gts = [(100, "hit")]
    preds = [(106, "hit")]  # 6 frames late
    assert match_events(preds, gts, fps=50, tolerance_s=0.1).by_type["hit"].tp == 0  # max 5
    assert match_events(preds, gts, fps=60, tolerance_s=0.1).by_type["hit"].tp == 1  # max 6


def test_types_are_matched_separately() -> None:
    gts = [(10, "serve"), (30, "bounce"), (50, "hit")]
    preds = [(11, "serve"), (31, "hit"), (52, "hit")]  # the bounce is called a hit
    counts = match_events(preds, gts, fps=50, tolerance_s=0.1)

    assert counts.by_type["serve"].tp == 1
    assert (counts.by_type["bounce"].tp, counts.by_type["bounce"].fn) == (0, 1)
    assert (counts.by_type["hit"].tp, counts.by_type["hit"].fp) == (1, 1)
    assert counts.gaps_s == pytest.approx([0.02, 0.04])


def test_row() -> None:
    gts = [(10, "serve"), (30, "bounce"), (50, "hit")]
    preds = [(11, "serve"), (31, "hit"), (52, "hit")]
    row = match_events(preds, gts, fps=50, tolerance_s=0.1).row()

    assert (row["GT"], row["TP"], row["FP"], row["FN"]) == (3, 2, 1, 1)
    assert row["Precision"] == pytest.approx(2 / 3)
    assert row["Recall"] == pytest.approx(2 / 3)
    assert row["F1-Score"] == pytest.approx(2 / 3)
    assert row["Serve F1"] == 1.0
    assert row["Hit F1"] == pytest.approx(2 / 3)  # P = 1/2, R = 1
    assert row["Bounce F1"] == 0.0
    assert row["Timing error (ms)"] == pytest.approx(30.0)


def test_nothing_to_find_and_nothing_found_scores_one() -> None:
    row = match_events([(30, "hit")], [(30, "hit")], fps=50, tolerance_s=0.1).row()
    assert row["Serve F1"] == 1.0  # no serve annotated, no serve predicted
    assert row["Bounce F1"] == 1.0


def test_no_prediction_scores_zero() -> None:
    """The starting point of the suite: annotations, no detector."""
    row = match_events([], [(10, "serve"), (30, "bounce")], fps=50, tolerance_s=0.1).row()
    assert (row["TP"], row["FN"], row["F1-Score"], row["Serve F1"]) == (0, 2, 0.0, 0.0)
    assert row["Hit F1"] == 1.0
    assert row["Timing error (ms)"] is None


def test_counts_add_up() -> None:
    a = match_events([(10, "hit")], [(10, "hit")], fps=50, tolerance_s=0.1)
    b = match_events([], [(5, "bounce")], fps=50, tolerance_s=0.1)
    total = a + b
    assert total.all_types.tp == 1
    assert total.all_types.fn == 1
    assert sum(EventCounts().all_types.__dict__.values()) == 0
