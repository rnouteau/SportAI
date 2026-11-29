"""Draw tennis analysis predictions onto a video.

The overlay is encoded in H.264 (``libx264``, ``yuv420p``, ``+faststart``) so that
browsers can play it in a ``<video>`` tag: OpenCV's ``mp4v`` (MPEG-4 Part 2) is not
supported by Chrome / Firefox. The encoder is the ffmpeg shipped with the
``imageio-ffmpeg`` package: nothing to install on the machine.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from loguru import logger

from pipeline.objects.tennis.tennis_analysis import TennisAnalysis
from pipeline.objects.tennis.tennis_court_schema import TennisCourtSchema
from pipeline.video_reader import VideoReader

BALL_COLOR = (0, 255, 255)
PLAYER_COLOR = (255, 128, 0)
LEGS_COLOR = (0, 215, 255)
COURT_COLOR = (0, 255, 0)
KEYPOINT_COLOR = (255, 0, 255)
# Events (BGR), same colours as the ball annotator: serve green, hit orange, bounce red.
EVENT_COLORS = {"serve": (94, 197, 34), "hit": (22, 115, 249), "bounce": (72, 29, 225)}
EVENT_SHOW_SECONDS = 0.6  # an event stays on screen this long (one frame is too short to see)
# One colour per track id (BGR), so an id switch is visible at a glance.
ID_PALETTE = (
    (255, 128, 0),
    (0, 128, 255),
    (60, 200, 60),
    (200, 60, 200),
    (0, 200, 200),
    (60, 60, 255),
    (255, 200, 120),
    (120, 255, 200),
)


def player_color(track_id: int | None) -> tuple[int, int, int]:
    """Colour of a player box: fixed per track id, default colour without id."""
    if track_id is None:
        return PLAYER_COLOR
    return ID_PALETTE[track_id % len(ID_PALETTE)]


def _player_label(player_id: int | None, track_id: int | None) -> str:
    """``"P1 #7"`` (selected player + tracker id), ``"ID 7"`` or ``""``."""
    if player_id is not None:
        return f"P{player_id} #{track_id}" if track_id is not None else f"P{player_id}"
    return f"ID {track_id}" if track_id is not None else ""


def _draw_label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Text on a filled box whose bottom-left corner is (x, y); kept inside the image."""
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, min(x, frame.shape[1] - w - 4))
    y = max(h + baseline + 2, y)
    cv2.rectangle(frame, (x, y - h - baseline - 2), (x + w + 4, y), color, -1)
    cv2.putText(frame, text, (x + 2, y - baseline), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def _draw_ball(frame: np.ndarray, analysis_frame) -> None:
    ball = analysis_frame.ball
    if ball is None or len(ball.position) < 2:
        return
    x, y = int(round(ball.position[0])), int(round(ball.position[1]))
    cv2.circle(frame, (x, y), 6, BALL_COLOR, 2, cv2.LINE_AA)
    conf = ball.confidence
    if conf is not None:
        cv2.putText(
            frame,
            f"ball {conf:.2f}",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            BALL_COLOR,
            1,
            cv2.LINE_AA,
        )


def _draw_players(frame: np.ndarray, analysis_frame) -> None:
    for player in analysis_frame.players:
        track_id, player_id = player.track_id, player.player_id
        # Colour follows the stable player id when the selector ran, else the tracker id.
        color = player_color(player_id if player_id is not None else track_id)
        bbox = player.bbox
        if bbox is not None and len(bbox) >= 4:
            x0, y0, x1, y1 = (int(round(v)) for v in bbox[:4])
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
            label = _player_label(player_id, track_id)
            if label:
                _draw_label(frame, label, x0, y0 - 2, color)

        image_pt = player.feet
        if image_pt is not None:
            px, py = int(round(image_pt.x)), int(round(image_pt.y))
            cv2.circle(frame, (px, py), 4, LEGS_COLOR, -1, cv2.LINE_AA)
            court = player.court
            if court is not None:
                cv2.putText(
                    frame,
                    f"d={court.distance:.1f}m",
                    (px + 6, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    LEGS_COLOR,
                    1,
                    cv2.LINE_AA,
                )


def recent_events(
    analysis: TennisAnalysis, frame_id: int, show_frames: int
) -> list[tuple[int, str, str, tuple[int, int] | None]]:
    """Events of the last ``show_frames`` frames: ``(frame, type, label, ball pixel)``."""
    events = []
    for i in range(max(0, frame_id - show_frames + 1), frame_id + 1):
        source = analysis.frames[i]
        event = source.event
        if event is None:
            continue
        label = event.type.upper() + (f" P{event.player_id}" if event.player_id else "")
        ball = source.ball
        pixel = (
            (int(round(ball.position[0])), int(round(ball.position[1])))
            if ball is not None and len(ball.position) >= 2
            else None
        )
        events.append((i, event.type, label, pixel))
    return events


def _draw_events(
    frame: np.ndarray, analysis: TennisAnalysis, frame_id: int, show_frames: int
) -> None:
    """Each recent event: a ring where the ball was, and its name in the top-left corner."""
    events = recent_events(analysis, frame_id, show_frames)
    for _, event_type, _label, pixel in events:
        color = EVENT_COLORS.get(event_type, BALL_COLOR)
        if pixel is not None:
            cv2.circle(frame, pixel, 14, color, 3, cv2.LINE_AA)
    if events:
        _, event_type, label, _ = events[-1]
        color = EVENT_COLORS.get(event_type, BALL_COLOR)
        font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
        (w, h), baseline = cv2.getTextSize(label, font, scale, thickness)
        cv2.rectangle(frame, (10, 10), (10 + w + 16, 10 + h + baseline + 12), (0, 0, 0), -1)
        cv2.putText(frame, label, (18, 16 + h), font, scale, color, thickness, cv2.LINE_AA)


def _draw_court(frame: np.ndarray, analysis_frame, analysis: TennisAnalysis) -> None:
    homo = analysis_frame.homography
    if homo is None:
        return

    schema = analysis.court_schema
    if homo.matrix is not None and isinstance(schema, TennisCourtSchema):
        h_img_to_court = np.asarray(homo.matrix, dtype=np.float64)
        try:
            h_court_to_img = np.linalg.inv(h_img_to_court)
        except np.linalg.LinAlgError:
            logger.warning("Homography matrix is not invertible; skipping court lines")
            return
        for (x0, y0), (x1, y1) in schema.overlay_segments_m():
            pts = np.array([[[x0, y0], [x1, y1]]], dtype=np.float64)
            proj = cv2.perspectiveTransform(pts, h_court_to_img).reshape(-1, 2)
            p0 = (int(round(proj[0, 0])), int(round(proj[0, 1])))
            p1 = (int(round(proj[1, 0])), int(round(proj[1, 1])))
            cv2.line(frame, p0, p1, COURT_COLOR, 2, cv2.LINE_AA)
        return

    keypoints = homo.keypoints
    if not keypoints:
        return
    for pt in keypoints:
        if len(pt) < 2:
            continue
        cv2.drawMarker(
            frame,
            (int(round(pt[0])), int(round(pt[1]))),
            KEYPOINT_COLOR,
            markerType=cv2.MARKER_CROSS,
            markerSize=10,
            thickness=1,
        )


def render_overlay_video(
    video_reader: VideoReader,
    analysis: TennisAnalysis,
    output_path: str | Path,
) -> None:
    """Write an annotated video next to the analysis predictions."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fps = float(video_reader.fps) if video_reader.fps and video_reader.fps > 0 else 25.0
    size = (int(video_reader.width), int(video_reader.height))
    n_frames = min(len(analysis.frames), video_reader.frame_count)
    show_frames = max(1, round(EVENT_SHOW_SECONDS * fps))
    logger.info(f"Writing overlay video to {out} ({n_frames} frames, H.264)")

    writer = imageio_ffmpeg.write_frames(
        str(out),
        size,
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",  # the pixel format every browser decodes
        quality=None,  # use the crf below instead of imageio's own quality scale
        macro_block_size=2,  # yuv420p only needs even sizes
        output_params=["-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"],
    )
    writer.send(None)  # start the ffmpeg process
    try:
        for frame_id, image in video_reader.iter_frames():
            if frame_id >= n_frames:
                break
            canvas = image.copy()
            analysis_frame = analysis.frames[frame_id]
            _draw_ball(canvas, analysis_frame)
            _draw_players(canvas, analysis_frame)
            _draw_court(canvas, analysis_frame, analysis)
            _draw_events(canvas, analysis, frame_id, show_frames)
            # OpenCV draws in BGR, ffmpeg expects RGB.
            writer.send(np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
    finally:
        writer.close()
    logger.info(f"Overlay video saved: {out}")
