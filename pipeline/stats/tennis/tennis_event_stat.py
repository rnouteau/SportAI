"""TennisEventStat: serves, hits and bounces from the ball trajectory and the players.

A hit and a bounce both break the trajectory of the ball. So:

1. **Clean** the ball positions (``ball_trajectory``): isolated jumps removed, short gaps
   interpolated. ``frame.ball`` is not modified (the ball suite evaluates it).
2. **Candidates**: the frames where the ball velocity changes the most (``kink_scores``),
   one per break (``pick_peaks``).
3. **Hit or bounce**: the side of the court is the player whose feet are closest to the
   ball height in the image. A hit sends the ball towards the opponent; a bounce does not
   change who the ball is going to. The speed towards the opponent just after the break
   is measured in player heights per second (the player of that side gives the
   perspective scale): above ``hit_speed_near`` / ``hit_speed_far``, and with the ball
   within ``reach`` of that player, it is a hit. The far threshold is lower: the far player
   sends the ball up as much as towards the camera, which hides the approach in the image.
   A ball that goes back the other way left / right is a hit too: a bounce never does
   that (a lob from the far player keeps going up the image but changes side).
4. **Serve**: a rally (events less than ``serve_quiet_seconds`` apart) starts with a serve.
   Its first break with the ball tossed above a player and sent away from him is the
   serve, and the breaks before it are dropped (players bouncing the ball before serving).
5. **Physics clean-up**: a bounce less than ``min_flight_seconds`` after a hit or a
   bounce (``min_serve_flight_seconds`` after a serve) cannot be real: of the two breaks,
   only the stronger is kept.
6. **Enrich**: ``player_id`` of the hitter; court position (metres) of the bounces.
7. **Summary** (``final_stats``): ``serves`` and ``hits`` of each player, and the rallies
   (``TennisRally``: first and last frame, number of shots).

Output: ``frame.event`` (``TennisEvent``) on the frame of each event. Needs the ball, the
players with ``player_id`` and ``side`` (``TennisPlayerSideStat``,
``TennisPlayerSelectorStat``) and, for the bounce positions, the homography.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from loguru import logger

from pipeline.objects.position import CourtPosition
from pipeline.objects.tennis.tennis_analysis import TennisAnalysis
from pipeline.objects.tennis.tennis_event import BOUNCE, HIT, SERVE, TennisEvent
from pipeline.objects.tennis.tennis_player_at_frame import FAR, NEAR
from pipeline.objects.tennis.tennis_rally import TennisRally
from pipeline.stats.stat import Stat
from pipeline.stats.tennis.ball_trajectory import (
    fill_short_gaps,
    kink_scores,
    mean_velocity,
    pick_peaks,
    positions_array,
    remove_outliers,
)
from pipeline.video_reader import VideoReader

DEFAULT_FPS = 30.0
DEFAULT_HEIGHT = 720.0


@dataclass(frozen=True)
class EventConfig:
    window_seconds: float = 0.1  # velocity before / after a frame for the break score
    min_kink: float = 0.2  # min break score, in frame heights per second
    min_event_gap_seconds: float = 0.14  # closer breaks: only the strongest is kept
    max_ball_speed: float = 6.0  # frame heights per second; faster jumps are outliers
    max_fill_seconds: float = 0.1  # longer gaps are not interpolated
    direction_seconds: float = 0.2  # velocity window after a break, for its direction
    hit_speed_near: float = 2.5  # player heights / s towards the opponent: near side hit
    hit_speed_far: float = -1.5  # same for the far side
    reach: float = 1.0  # max ball-to-box distance for a hit, in player heights
    min_lateral_speed: float = 0.03  # frame heights / s: left / right reversal must exceed it
    min_flight_seconds: float = 0.45  # shortest time from a hit / bounce to the next bounce
    min_serve_flight_seconds: float = 0.25  # same after a serve (faster ball)
    serve_quiet_seconds: float = 2.0  # no event during this time before a serve
    player_fill_seconds: float = 0.5  # a missing player box is taken from this close

    @classmethod
    def from_dict(cls, config: dict | None) -> EventConfig:
        config = config or {}
        return cls(**{f.name: float(config[f.name]) for f in fields(cls) if f.name in config})


@dataclass(frozen=True)
class Box:
    player_id: int | None
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 1.0)

    def distance(self, x: float, y: float) -> float:
        """Distance from a point to the box (0 inside), in heights of the box."""
        dx = max(self.x0 - x, 0.0, x - self.x1)
        dy = max(self.y0 - y, 0.0, y - self.y1)
        return float(np.hypot(dx, dy)) / self.height


@dataclass(frozen=True)
class Candidate:
    frame: int
    score: float  # how much the trajectory breaks there (kink score)


def player_boxes(analysis: TennisAnalysis, fill_frames: int) -> dict[str, list[Box | None]]:
    """Per side (near / far), the box of its player on each frame, a missing box being
    taken from the closest frame at most ``fill_frames`` away."""
    n = len(analysis.frames)
    boxes: dict[str, list[Box | None]] = {NEAR: [None] * n, FAR: [None] * n}
    for i, frame in enumerate(analysis.frames):
        for player in frame.players:
            if player.side in boxes and player.bbox is not None:
                x0, y0, x1, y1 = (float(v) for v in player.bbox[:4])
                boxes[player.side][i] = Box(player.player_id, x0, y0, x1, y1)
    for side, per_frame in boxes.items():
        known = [i for i, box in enumerate(per_frame) if box is not None]
        if not known:
            continue
        filled: list[Box | None] = []
        for i in range(n):
            j = min(known, key=lambda k: abs(k - i))
            filled.append(per_frame[j] if abs(j - i) <= fill_frames else None)
        boxes[side] = filled
    return boxes


def rally_groups(frames: list[int], quiet: int) -> list[list[int]]:
    """Indices of the sorted ``frames`` grouped into rallies: a gap of more than ``quiet``
    frames starts a new rally."""
    groups: list[list[int]] = []
    for i, frame in enumerate(frames):
        if groups and frame - frames[groups[-1][-1]] <= quiet:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def court_side(y: float, near: Box | None, far: Box | None) -> str | None:
    """Side whose player's feet are the closest to the ball height in the image."""
    if near is None and far is None:
        return None
    if near is None:
        return FAR
    if far is None:
        return NEAR
    return NEAR if abs(near.y1 - y) <= abs(far.y1 - y) else FAR


class TennisEventStat(Stat[TennisAnalysis]):
    """Ball events (see the module docstring). Config keys: see ``EventConfig``."""

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        self.event_config = EventConfig.from_dict(config)

    # ---- trajectory ----------------------------------------------------------------------

    def clean_positions(self, analysis: TennisAnalysis, fps: float, height: float) -> np.ndarray:
        cfg = self.event_config
        balls = [frame.ball.position if frame.ball else None for frame in analysis.frames]
        positions = remove_outliers(positions_array(balls), cfg.max_ball_speed * height / fps)
        return fill_short_gaps(positions, round(cfg.max_fill_seconds * fps))

    def candidates(self, positions: np.ndarray, fps: float, height: float) -> list[Candidate]:
        cfg = self.event_config
        window = max(1, round(cfg.window_seconds * fps))
        scores = kink_scores(positions, window)
        peaks = pick_peaks(
            scores, cfg.min_kink * height / fps, round(cfg.min_event_gap_seconds * fps)
        )
        return [Candidate(t, float(scores[t])) for t in peaks]

    # ---- classification ------------------------------------------------------------------

    def lateral_reversal(
        self, positions: np.ndarray, start: int, t: int, end: int, min_speed: float
    ) -> bool:
        """The ball goes the other way left / right after ``t``: a bounce never does that."""
        before = mean_velocity(positions, start, t - 1)
        after = mean_velocity(positions, t + 2, end)
        if before is None or after is None:
            return False
        return before[0] * after[0] < 0 and min(abs(before[0]), abs(after[0])) >= min_speed

    def speed_to_opponent(
        self, positions: np.ndarray, t: int, end: int, side: str, box: Box, fps: float
    ) -> float | None:
        """Player heights per second towards the other side, just after the frame ``t``."""
        velocity = mean_velocity(positions, t + 2, end)
        if velocity is None:
            return None
        towards = -velocity[1] if side == NEAR else velocity[1]  # near player: up the image
        return float(towards) * fps / box.height

    def classify(
        self,
        positions: np.ndarray,
        candidates: list[Candidate],
        boxes: dict[str, list[Box | None]],
        fps: float,
        height: float,
    ) -> list[tuple[Candidate, str, Box | None]]:
        cfg = self.event_config
        direction = max(3, round(cfg.direction_seconds * fps))
        min_lateral = cfg.min_lateral_speed * height / fps  # pixels per frame
        events: list[tuple[Candidate, str, Box | None]] = []
        servers: dict[int, Box] = {}  # frames that look like a serve -> server, see find_serves
        for k, candidate in enumerate(candidates):
            t = candidate.frame
            ball = (float(positions[t][0]), float(positions[t][1]))  # a peak has a ball
            side = court_side(ball[1], boxes[NEAR][t], boxes[FAR][t])
            box = boxes[side][t] if side else None
            # The directions are read between the previous and the next break at most
            previous_frame = candidates[k - 1].frame if k > 0 else 0
            next_frame = candidates[k + 1].frame if k + 1 < len(candidates) else len(positions)
            end = min(t + 2 + direction, next_frame)
            server = self.serving_box(ball, [boxes[NEAR][t], boxes[FAR][t]])
            if server is not None:
                server_side = NEAR if server is boxes[NEAR][t] else FAR
                speed = self.speed_to_opponent(positions, t, end, server_side, server, fps)
                if speed is not None and speed > 0:  # tossed above him and sent away
                    servers[t] = server
            if side is None or box is None:
                events.append((candidate, BOUNCE, None))
                continue
            speed = self.speed_to_opponent(positions, t, end, side, box, fps)
            threshold = cfg.hit_speed_near if side == NEAR else cfg.hit_speed_far
            in_reach = box.distance(*ball) <= cfg.reach
            towards_opponent = speed is not None and speed > threshold
            lateral = self.lateral_reversal(
                positions, max(t - direction, previous_frame), t, end, min_lateral
            )
            is_hit = in_reach and (towards_opponent or lateral)
            events.append((candidate, HIT if is_hit else BOUNCE, box))
        events = self.find_serves(events, servers, fps)
        return self.drop_impossible_bounces(events, fps)

    def serving_box(self, ball: tuple[float, float], boxes: list[Box | None]) -> Box | None:
        """The player under the ball: ball above the top of his box (the toss), at most
        ``1.2`` heights above it and half a height aside, and not on the other player.
        Both players are checked: with the perspective, the ball tossed by the near player
        is closer to the far player's feet."""
        x, y = ball
        for box in boxes:
            if box is None:
                continue
            above = (box.y0 + 0.1 * box.height - y) / box.height
            aside = max(box.x0 - x, 0.0, x - box.x1) / box.height
            others = [other for other in boxes if other is not None and other is not box]
            on_other = any(other.distance(x, y) <= 0.5 for other in others)
            if 0 <= above <= 1.2 and aside <= 0.5 and not on_other:
                return box
        return None

    def find_serves(
        self,
        events: list[tuple[Candidate, str, Box | None]],
        servers: dict[int, Box],
        fps: float,
    ) -> list[tuple[Candidate, str, Box | None]]:
        """A rally starts with a serve.

        Events are grouped into rallies (no event for ``serve_quiet_seconds`` in between).
        In each rally, the first break that looks like a serve (ball tossed above a player
        and sent away from him) is the serve, and what comes before it is dropped (players
        bouncing the ball before serving, ball sent back to the server...). A rally without
        such a break is kept as it is (clip cut in the middle of a rally, serve not seen).
        """
        quiet = round(self.event_config.serve_quiet_seconds * fps)
        groups = rally_groups([candidate.frame for candidate, _, _ in events], quiet)
        kept = []
        for rally in ([events[i] for i in group] for group in groups):
            first = next((i for i, (c, _, _) in enumerate(rally) if c.frame in servers), None)
            if first is None:
                kept += rally
                continue
            candidate = rally[first][0]
            kept.append((candidate, SERVE, servers[candidate.frame]))
            kept += rally[first + 1 :]
        return kept

    def drop_impossible_bounces(
        self, events: list[tuple[Candidate, str, Box | None]], fps: float
    ) -> list[tuple[Candidate, str, Box | None]]:
        """A bounce too soon after the previous event cannot be real (the ball has no time to
        fly): of the two breaks, only the stronger is kept."""
        cfg = self.event_config
        kept: list[tuple[Candidate, str, Box | None]] = []
        for event in events:
            candidate, kind, _ = event
            if kind == BOUNCE and kept:
                previous, previous_kind, _ = kept[-1]
                flight = (
                    cfg.min_serve_flight_seconds
                    if previous_kind == SERVE
                    else cfg.min_flight_seconds
                )
                if candidate.frame - previous.frame < round(flight * fps):
                    if previous_kind == SERVE or previous.score >= candidate.score:
                        continue
                    kept.pop()
            kept.append(event)
        return kept

    # ---- run -----------------------------------------------------------------------------

    def bounce_court(
        self, analysis: TennisAnalysis, t: int, ball: tuple[float, float]
    ) -> CourtPosition | None:
        """Court position (metres) of a bounce, with the homography of its frame."""
        homography = analysis.frames[t].homography
        if analysis.court_schema is None or homography is None or homography.matrix is None:
            return None
        return CourtPosition.from_image(ball, homography.matrix, analysis.court_schema)

    def run(self, video_reader: VideoReader, analysis: TennisAnalysis) -> None:
        video = analysis.video or {}
        fps = float(video.get("fps") or DEFAULT_FPS)
        height = float(video.get("height") or DEFAULT_HEIGHT)
        for frame in analysis.frames:
            frame.event = None

        positions = self.clean_positions(analysis, fps, height)
        candidates = self.candidates(positions, fps, height)
        boxes = player_boxes(analysis, round(self.event_config.player_fill_seconds * fps))

        for candidate, kind, box in self.classify(positions, candidates, boxes, fps, height):
            event = TennisEvent(type=kind)
            if kind in (SERVE, HIT) and box is not None:
                event.player_id = box.player_id
            elif kind == BOUNCE:
                x, y = positions[candidate.frame]
                event.court = self.bounce_court(analysis, candidate.frame, (float(x), float(y)))
            analysis.frames[candidate.frame].event = event

        self.summarize(analysis, fps)

    def summarize(self, analysis: TennisAnalysis, fps: float) -> None:
        """Shots of each player and the rallies, in ``final_stats``."""
        events = [(f.id, f.event) for f in analysis.frames if f.event is not None]
        for player in analysis.final_stats.players:
            player.serves = sum(e.type == SERVE and e.player_id == player.id for _, e in events)
            player.hits = sum(e.type == HIT and e.player_id == player.id for _, e in events)

        quiet = round(self.event_config.serve_quiet_seconds * fps)
        rallies = [
            TennisRally(
                start_frame=events[group[0]][0],
                end_frame=events[group[-1]][0],
                shots=sum(events[i][1].type in (SERVE, HIT) for i in group),
            )
            for group in rally_groups([frame for frame, _ in events], quiet)
        ]
        analysis.final_stats.rallies = [r for r in rallies if r.shots > 0]  # not bounces alone
        counts = {kind: sum(e.type == kind for _, e in events) for kind in (SERVE, HIT, BOUNCE)}
        logger.info(f"Events: {counts}, {len(analysis.final_stats.rallies)} rallies")
