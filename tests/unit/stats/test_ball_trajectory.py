"""Ball trajectory helpers (pipeline/stats/tennis/ball_trajectory.py) on synthetic tracks."""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.stats.tennis.ball_trajectory import (
    fill_short_gaps,
    find_gaps,
    kink_scores,
    mean_velocity,
    pick_peaks,
    positions_array,
    remove_outliers,
)

NAN = float("nan")


def _line(n: int, start: tuple[float, float], velocity: tuple[float, float]) -> np.ndarray:
    t = np.arange(n, dtype=float)[:, None]
    return np.asarray(start, dtype=float) + t * np.asarray(velocity, dtype=float)


def test_positions_array_puts_nan_where_there_is_no_ball() -> None:
    positions = positions_array([[1, 2], None, [3, 4]])
    assert positions[0].tolist() == [1, 2]
    assert np.isnan(positions[1]).all()


def test_remove_outliers_drops_an_isolated_jump() -> None:
    positions = _line(10, (0, 0), (2, 0))
    positions[4] = [300, 300]  # far from both neighbours
    positions[7:10] = NAN
    positions[8] = [16, 0]  # alone between two gaps: nothing to compare with, kept

    cleaned = remove_outliers(positions, max_step=50)

    assert np.isnan(cleaned[4]).all()
    assert cleaned[8].tolist() == [16, 0]
    assert cleaned[3].tolist() == [6, 0]  # the others stay
    assert not np.isnan(positions[4]).any()  # the input is not modified


def test_find_gaps() -> None:
    positions = positions_array([None, [0, 0], None, None, [1, 1], None])
    assert find_gaps(positions) == [(0, 1), (2, 4), (5, 6)]


def test_fill_short_gaps_interpolates_only_short_inner_gaps() -> None:
    positions = positions_array([[0, 0], None, None, [3, 3], None, None, None, None, [8, 8], None])

    filled = fill_short_gaps(positions, max_frames=2)

    assert filled[1].tolist() == [1, 1]
    assert filled[2].tolist() == [2, 2]
    assert np.isnan(filled[5]).all()  # 4 frames: too long
    assert np.isnan(filled[9]).all()  # at the end: nothing after to interpolate to


def test_kink_score_peaks_where_the_trajectory_breaks() -> None:
    # straight down for 20 frames, then straight up (a bounce in the image) from frame 19
    down = _line(20, (0, 0), (1, 5))
    positions = np.vstack([down, _line(21, tuple(down[-1]), (1, -5))[1:]])
    scores = kink_scores(positions, window=5)

    assert int(np.nanargmax(scores)) == 19
    assert scores[19] == pytest.approx(10.0)  # |(1, -5) - (1, 5)|
    assert scores[10] == pytest.approx(0.0)  # straight flight
    assert np.isnan(scores[2])  # not enough frames before


def test_kink_score_is_nan_next_to_a_gap() -> None:
    positions = _line(20, (0, 0), (1, 1))
    positions[12] = NAN
    scores = kink_scores(positions, window=3)
    assert np.isnan(scores[9]) and np.isnan(scores[12]) and np.isnan(scores[15])
    assert not np.isnan(scores[8])


def test_pick_peaks_keeps_one_frame_per_break() -> None:
    scores = np.array([0, 1, 5, 4, 0, 0, 0, 0, 3, 0, 2.5, NAN])
    assert pick_peaks(scores, threshold=2, min_distance=3) == [2, 8]
    assert pick_peaks(scores, threshold=2, min_distance=1) == [2, 8, 10]
    assert pick_peaks(scores, threshold=6, min_distance=1) == []


def test_mean_velocity_ignores_missing_frames() -> None:
    positions = _line(10, (0, 0), (2, -3))
    positions[4] = NAN
    assert mean_velocity(positions, 0, 10) == pytest.approx([2, -3])
    assert mean_velocity(positions, 3, 6) is None  # only 2 frames with a ball
    assert mean_velocity(positions, -5, 3) == pytest.approx([2, -3])  # clipped to the array
