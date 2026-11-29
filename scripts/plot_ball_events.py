"""Plot the ball trajectory of an analysis with its events, to tune the event detection.

    python scripts/plot_ball_events.py outputs/tennis/<id>/stats.json --annotation clip.csv

Two rows: ball ``x`` and ball ``y`` (pixels, ``y`` pointing down as in the image) over the
frames, plus the feet of each player. Vertical lines: detected events (solid, from
``frame.event``) and annotated events (dashed, ``event`` column of the ball annotator CSV),
coloured by type. A missed event is a dashed line alone, a false one a solid line alone.
Writes ``<analysis>_events.png`` next to the analysis (or ``--output``).

matplotlib is installed with ultralytics (it is not a dependency of the pipeline itself).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a script from anywhere
from pipeline.objects.tennis.tennis_analysis import TennisAnalysis  # noqa: E402
from tests.evaluation.event_evaluation import annotated_events  # noqa: E402

COLORS = {"serve": "tab:green", "hit": "tab:orange", "bounce": "tab:red"}


def plot(analysis: TennisAnalysis, annotated: list[tuple[int, str]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = analysis.frames
    ids = [f.id for f in frames]
    xs = [f.ball.position[0] if f.ball else None for f in frames]
    ys = [f.ball.position[1] if f.ball else None for f in frames]

    fig, (ax_x, ax_y) = plt.subplots(2, 1, figsize=(max(12, len(frames) / 25), 8), sharex=True)
    ax_x.plot(ids, xs, ".", ms=3, color="tab:blue")
    ax_y.plot(ids, ys, ".", ms=3, color="tab:blue", label="ball")
    player_ids = sorted({p.player_id for f in frames for p in f.players if p.player_id})
    for player_id, color in zip(player_ids, ["tab:purple", "tab:brown", "tab:gray"], strict=False):
        feet = []
        for frame in frames:
            box = next((p.bbox for p in frame.players if p.player_id == player_id), None)
            feet.append(box[3] if box else None)
        ax_y.plot(ids, feet, "-", lw=0.8, alpha=0.6, color=color, label=f"feet P{player_id}")

    detected = [(f.id, f.event.type) for f in frames if f.event is not None]
    for axis in (ax_x, ax_y):
        for frame_id, kind in detected:
            axis.axvline(frame_id, color=COLORS[kind], lw=1.5)
        for frame_id, kind in annotated:
            axis.axvline(frame_id, color=COLORS[kind], lw=1.5, ls="--", alpha=0.7)

    ax_x.set_ylabel("ball x (px)")
    ax_y.set_ylabel("ball y (px)")
    ax_y.invert_yaxis()  # as in the image: the top of the plot is the top of the image
    ax_y.set_xlabel("frame")
    handles = [plt.Line2D([], [], color=c, label=k) for k, c in COLORS.items()]
    handles += [
        plt.Line2D([], [], color="grey", label="detected"),
        plt.Line2D([], [], color="grey", ls="--", label="annotated"),
    ]
    ax_x.legend(handles=handles, loc="upper right", ncol=5)
    ax_y.legend(loc="upper right")
    video_path = str((analysis.video or {}).get("video_path", ""))
    title = re.split(r"[\\/]", video_path)[-1].replace(
        "\uff5c", "|"
    )  # Windows path, full-width bar
    ax_x.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=80)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis", type=Path, help="stats.json written by the pipeline")
    parser.add_argument("--annotation", type=Path, help="ball annotator CSV with events")
    parser.add_argument("--output", type=Path, help="PNG to write")
    args = parser.parse_args()

    analysis = TennisAnalysis.load_json(args.analysis)
    annotated = []
    if args.annotation:
        csv = pd.read_csv(args.annotation, keep_default_na=False, na_values=[""])
        annotated = annotated_events(csv)
    output = args.output or args.analysis.with_name(args.analysis.stem + "_events.png")
    plot(analysis, annotated, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
