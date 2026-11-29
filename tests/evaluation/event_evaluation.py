"""Event evaluator: the predicted ball events vs the annotated ones (``<video>.csv``).

Annotation: the CSV of ``tools/ball_annotator`` (``frame, x, y, event``); only ``event`` is
read. Prediction: ``frame["event"]["type"]`` in the pipeline output (``serve`` / ``hit`` /
``bounce``, written by ``TennisEventStat``).

An annotated event is found (TP) when a predicted event **of the same type** is at most
``tolerance_s`` seconds away. Matching is one-to-one, closest pairs first, type by type:
the predicted events left are false positives (FP), the annotated ones left are misses (FN).
The tolerance is in seconds so that 50 and 60 fps clips are judged the same way.

Per type, a clip with nothing to find and nothing predicted (no serve in a clip that starts
mid-rally) scores 1.0: there was nothing to get wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from pipeline.objects.tennis.tennis_event import TENNIS_EVENTS
from pipeline.run import run_pipeline
from tests.evaluation.base import SampleResult, VideoEvaluator
from tests.evaluation.metrics import Counts

DEFAULT_TOLERANCE_S = 0.1

Event = tuple[int, str]  # (frame, type)


def annotated_events(gt_df: pd.DataFrame) -> list[Event]:
    """Events of an annotation CSV (an old ``frame, x, y`` CSV has none)."""
    if "event" not in gt_df.columns:
        return []
    events = []
    for row in gt_df.itertuples(index=False):
        if pd.isna(row.event) or not str(row.event).strip():
            continue
        event = str(row.event).strip().lower()
        if event not in TENNIS_EVENTS:
            raise ValueError(f"frame {row.frame}: unknown event {row.event!r}")
        events.append((int(row.frame), event))
    return events


def predicted_events(frames: list[dict]) -> list[Event]:
    return [(int(frame["id"]), frame["event"]["type"]) for frame in frames if frame.get("event")]


def match_frames(preds: Sequence[int], gts: Sequence[int], max_gap: int) -> list[tuple[int, int]]:
    """One-to-one ``(pred frame, gt frame)`` pairs at most ``max_gap`` frames apart, closest first."""
    pairs = sorted(
        (abs(p - g), pi, gi)
        for pi, p in enumerate(preds)
        for gi, g in enumerate(gts)
        if abs(p - g) <= max_gap
    )
    used_preds: set[int] = set()
    used_gts: set[int] = set()
    matches = []
    for _, pi, gi in pairs:
        if pi in used_preds or gi in used_gts:
            continue
        used_preds.add(pi)
        used_gts.add(gi)
        matches.append((preds[pi], gts[gi]))
    return matches


def f1_score(counts: Counts) -> float:
    """F1, or 1.0 when there was nothing to find and nothing was predicted."""
    return 1.0 if counts.tp + counts.fp + counts.fn == 0 else counts.f1


@dataclass
class EventCounts:
    by_type: dict[str, Counts] = field(default_factory=lambda: {t: Counts() for t in TENNIS_EVENTS})
    gaps_s: list[float] = field(default_factory=list)  # |predicted - annotated| of each TP

    def __add__(self, other: EventCounts) -> EventCounts:
        return EventCounts(
            {t: self.by_type[t] + other.by_type[t] for t in TENNIS_EVENTS},
            self.gaps_s + other.gaps_s,
        )

    @property
    def all_types(self) -> Counts:
        return sum(self.by_type.values(), Counts())

    def row(self) -> dict:
        counts = self.all_types
        timing = sum(self.gaps_s) / len(self.gaps_s) * 1000 if self.gaps_s else None
        return {
            "GT": counts.tp + counts.fn,
            "TP": counts.tp,
            "FP": counts.fp,
            "FN": counts.fn,
            "Precision": counts.precision,
            "Recall": counts.recall,
            "F1-Score": f1_score(counts),
            **{f"{t.capitalize()} F1": f1_score(self.by_type[t]) for t in TENNIS_EVENTS},
            "Timing error (ms)": timing,
        }


def match_events(
    preds: list[Event], gts: list[Event], fps: float, tolerance_s: float
) -> EventCounts:
    max_gap = round(tolerance_s * fps)
    counts = EventCounts()
    for event_type in TENNIS_EVENTS:
        pred_frames = [f for f, t in preds if t == event_type]
        gt_frames = [f for f, t in gts if t == event_type]
        matches = match_frames(pred_frames, gt_frames, max_gap)
        counts.by_type[event_type] = Counts(
            tp=len(matches),
            fp=len(pred_frames) - len(matches),
            fn=len(gt_frames) - len(matches),
        )
        counts.gaps_s += [abs(p - g) / fps for p, g in matches]
    return counts


class EventEvaluator(VideoEvaluator):
    columns = ("GT", "Precision", "Recall", "F1-Score", "Serve F1", "Hit F1", "Bounce F1")

    def __init__(self, config: dict, directory: Path) -> None:
        super().__init__(config, directory)
        self.tolerance_s = float(self.evaluation.get("tolerance_s", DEFAULT_TOLERANCE_S))

    def ground_truth_path(self, video_path: Path) -> Path:
        return video_path.with_suffix(".csv")

    def evaluate(self, sample: tuple[Path, Path]) -> SampleResult:
        # Same as VideoEvaluator.evaluate, plus the fps (the tolerance is in seconds)
        video_path, gt_path = sample
        analysis = run_pipeline("tennis", str(video_path), self.config, test=True)
        if analysis is None:
            raise RuntimeError(f"The pipeline returned nothing for {video_path.name}")
        return self.evaluate_events(analysis["frames"], float(analysis["video"]["fps"]), gt_path)

    def evaluate_frames(self, frames: list[dict], gt_path: Path) -> SampleResult:
        raise NotImplementedError("events need the fps: use evaluate_events")

    def evaluate_events(self, frames: list[dict], fps: float, gt_path: Path) -> SampleResult:
        gt_df = pd.read_csv(gt_path, keep_default_na=False, na_values=[""])
        counts = match_events(
            predicted_events(frames), annotated_events(gt_df), fps, self.tolerance_s
        )
        return SampleResult(counts.row(), counts)

    def total(self, results: list[SampleResult]) -> dict:
        return sum((r.extra for r in results), EventCounts()).row()
