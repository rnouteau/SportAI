import type { EventSummary } from "../api/client";
import { HALF_DOUBLES, HALF_LENGTH, HALF_SINGLES, SERVICE_LINE, isIn } from "../utils/court";
import { EVENT_STYLES } from "./eventStyles";

type BounceMapProps = {
  events: EventSummary[];
};

const MARGIN_X = 2.5; // metres of ground shown around the court
const MARGIN_Y = 3;

/**
 * The court seen from above with the bounces of the clip: filled dot in, ring out. The
 * near side of the video is at the bottom (court y is negative there, the SVG y points
 * down: svg y = -court y).
 */
export default function BounceMap({ events }: BounceMapProps) {
  const bounces = events.filter(
    (e): e is EventSummary & { court_x: number; court_y: number } =>
      e.type === "bounce" && e.court_x != null && e.court_y != null,
  );
  const inside = bounces.filter((b) => isIn(b.court_x, b.court_y)).length;
  const w = HALF_DOUBLES + MARGIN_X;
  const h = HALF_LENGTH + MARGIN_Y;
  const color = EVENT_STYLES.bounce.color;

  return (
    <figure className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <svg
        viewBox={`${-w} ${-h} ${2 * w} ${2 * h}`}
        className="mx-auto h-80 w-auto"
        role="img"
        aria-label={`Court with ${bounces.length} bounces`}
      >
        <rect x={-w} y={-h} width={2 * w} height={2 * h} fill="#3f7d5a" rx={0.6} />
        <g fill="none" stroke="white" strokeWidth={0.08}>
          <rect
            x={-HALF_DOUBLES}
            y={-HALF_LENGTH}
            width={2 * HALF_DOUBLES}
            height={2 * HALF_LENGTH}
          />
          <line x1={-HALF_SINGLES} y1={-HALF_LENGTH} x2={-HALF_SINGLES} y2={HALF_LENGTH} />
          <line x1={HALF_SINGLES} y1={-HALF_LENGTH} x2={HALF_SINGLES} y2={HALF_LENGTH} />
          <line x1={-HALF_SINGLES} y1={-SERVICE_LINE} x2={HALF_SINGLES} y2={-SERVICE_LINE} />
          <line x1={-HALF_SINGLES} y1={SERVICE_LINE} x2={HALF_SINGLES} y2={SERVICE_LINE} />
          <line x1={0} y1={-SERVICE_LINE} x2={0} y2={SERVICE_LINE} />
          <line x1={-w} y1={0} x2={w} y2={0} strokeWidth={0.15} strokeDasharray="0.3 0.2" />
        </g>
        {bounces.map((b) => {
          const x = Math.min(Math.max(b.court_x, -w + 0.3), w - 0.3);
          const y = Math.min(Math.max(-b.court_y, -h + 0.3), h - 0.3);
          return isIn(b.court_x, b.court_y) ? (
            <circle key={b.frame} cx={x} cy={y} r={0.3} fill={color} stroke="white" strokeWidth={0.06} />
          ) : (
            <circle key={b.frame} cx={x} cy={y} r={0.3} fill="none" stroke={color} strokeWidth={0.12} />
          );
        })}
      </svg>
      <figcaption className="mt-2 text-center text-xs text-slate-500">
        {bounces.length} bounces: {inside} in, {bounces.length - inside} out (near side at the
        bottom)
      </figcaption>
    </figure>
  );
}
