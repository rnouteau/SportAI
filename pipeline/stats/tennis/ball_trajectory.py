"""Ball trajectory in the image: clean it, then find where it breaks (events).

Pure functions on a ``(n_frames, 2)`` float array of pixel positions, ``NaN`` where there
is no ball. Used by ``TennisEventStat``; kept free of the analysis objects so they can be
tested on synthetic trajectories.

Why the image and not the court? The homography is only right for points on the ground:
a ball in the air projects to a wrong place, the higher the worse. The trajectory is read
in pixels, and the ball is projected on the court only at a bounce, when it touches it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Gap = tuple[int, int]  # [start, end): the frames start .. end - 1 have no ball


def positions_array(balls: Sequence[Sequence[float] | None]) -> np.ndarray:
    """``(n, 2)`` array from one ``[x, y]`` (or ``None``) per frame."""
    positions = np.full((len(balls), 2), np.nan)
    for i, ball in enumerate(balls):
        if ball is not None:
            positions[i] = ball[:2]
    return positions


def remove_outliers(positions: np.ndarray, max_step: float) -> np.ndarray:
    """Drop the isolated jumps: a ball more than ``max_step`` pixels away from both its
    neighbours (the detector took a shoe or a logo for the ball on one frame)."""
    cleaned = positions.copy()
    for i in range(len(positions)):
        if np.isnan(positions[i]).any():
            continue
        steps = [
            np.linalg.norm(positions[i] - positions[j])
            for j in (i - 1, i + 1)
            if 0 <= j < len(positions) and not np.isnan(positions[j]).any()
        ]
        if steps and min(steps) > max_step:
            cleaned[i] = np.nan
    return cleaned


def find_gaps(positions: np.ndarray) -> list[Gap]:
    """Runs of frames without a ball, ``[start, end)``."""
    missing = np.isnan(positions).any(axis=1)
    gaps: list[Gap] = []
    start = None
    for i, gone in enumerate(missing):
        if gone and start is None:
            start = i
        elif not gone and start is not None:
            gaps.append((start, i))
            start = None
    if start is not None:
        gaps.append((start, len(positions)))
    return gaps


def fill_short_gaps(positions: np.ndarray, max_frames: int) -> np.ndarray:
    """Linear interpolation across the gaps of at most ``max_frames`` frames between two
    known positions (longer gaps: ball out of the frame, or between two points)."""
    filled = positions.copy()
    for start, end in find_gaps(positions):
        if start == 0 or end == len(positions) or end - start > max_frames:
            continue
        before, after = positions[start - 1], positions[end]
        for i in range(start, end):
            ratio = (i - start + 1) / (end - start + 1)
            filled[i] = before + ratio * (after - before)
    return filled


def kink_scores(positions: np.ndarray, window: int) -> np.ndarray:
    """How much the ball velocity changes at each frame, in pixels per frame.

    ``|v_after - v_before|`` with ``v_before`` the mean velocity over the ``window`` frames
    before and ``v_after`` over the ``window`` frames after. Flight along a smooth curve
    gives small values; a hit or a bounce breaks the curve and gives a peak.
    ``NaN`` where the ball is missing at ``t - window``, ``t`` or ``t + window``.
    """
    n = len(positions)
    scores = np.full(n, np.nan)
    for t in range(window, n - window):
        before = (positions[t] - positions[t - window]) / window
        after = (positions[t + window] - positions[t]) / window
        scores[t] = np.linalg.norm(after - before)
    return scores


def pick_peaks(scores: np.ndarray, threshold: float, min_distance: int) -> list[int]:
    """Frames whose score is at least ``threshold`` and the highest within ``min_distance``
    frames on each side (one frame per break, not the whole bump around it)."""
    peaks: list[int] = []
    for t in np.argsort(-np.nan_to_num(scores, nan=-np.inf)):
        if np.isnan(scores[t]) or scores[t] < threshold:
            break
        if all(abs(t - p) > min_distance for p in peaks):
            peaks.append(int(t))
    return sorted(peaks)


def mean_velocity(positions: np.ndarray, start: int, end: int) -> np.ndarray | None:
    """Least-squares velocity (pixels per frame) over the frames ``start .. end - 1`` that
    have a ball; ``None`` with fewer than 3 of them."""
    start, end = max(start, 0), min(end, len(positions))
    frames = np.arange(start, end)
    known = ~np.isnan(positions[start:end]).any(axis=1)
    if known.sum() < 3:
        return None
    t, points = frames[known], positions[start:end][known]
    return np.array([np.polyfit(t, points[:, k], 1)[0] for k in (0, 1)])
