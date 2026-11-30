import type { EventSummary, RallySummary } from "../api/client";
import { formatDuration } from "../utils/format";
import { EVENT_STYLES, eventLabel, type EventType } from "./eventStyles";

type EventTimelineProps = {
  events: EventSummary[];
  rallies: RallySummary[];
  duration: number; // seconds
  currentTime: number; // seconds, position of the video
  onSeek: (time: number) => void;
};

const ROWS: { title: string; types: EventType[] }[] = [
  { title: "Shots", types: ["serve", "hit"] },
  { title: "Bounces", types: ["bounce"] },
];

/** Percentage of the bar for a time, kept inside it. */
function position(time: number, duration: number): string {
  const ratio = duration > 0 ? time / duration : 0;
  return `${Math.min(Math.max(ratio, 0), 1) * 100}%`;
}

/**
 * The events of the clip along its duration: one row for the shots, one for the bounces,
 * the rallies as light bands and the video position as a line. Clicking an event moves
 * the video to it.
 */
export default function EventTimeline({
  events,
  rallies,
  duration,
  currentTime,
  onSeek,
}: EventTimelineProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <ul className="mb-3 flex flex-wrap gap-x-5 gap-y-1 text-sm text-slate-600">
        {Object.entries(EVENT_STYLES).map(([type, style]) => (
          <li key={type} className="flex items-center gap-1.5">
            <span
              className="inline-block size-2.5 rounded-full"
              style={{ backgroundColor: style.color }}
            />
            {style.label}: {events.filter((e) => e.type === type).length}
          </li>
        ))}
      </ul>

      <div className="grid grid-cols-[4.5rem_1fr] items-center gap-y-2">
        {ROWS.map((row) => (
          <div key={row.title} className="contents">
            <span className="text-xs font-medium text-slate-500 uppercase">{row.title}</span>
            <div className="relative h-8 rounded-md bg-slate-100">
              {rallies.map((rally) => (
                <div
                  key={rally.start_s}
                  className="absolute inset-y-0 rounded-md bg-blue-100"
                  style={{
                    left: position(rally.start_s, duration),
                    width: `calc(${position(rally.end_s, duration)} - ${position(rally.start_s, duration)})`,
                  }}
                />
              ))}
              {events
                .filter((event) => row.types.includes(event.type))
                .map((event) => (
                  <button
                    key={event.frame}
                    type="button"
                    onClick={() => onSeek(event.time_s)}
                    title={`${eventLabel(event)} - ${formatDuration(event.time_s)}`}
                    aria-label={`${eventLabel(event)} at ${formatDuration(event.time_s)}`}
                    className="absolute inset-y-1 w-1.5 -translate-x-1/2 rounded-full transition hover:scale-x-150 focus-visible:outline-2 focus-visible:outline-blue-600"
                    style={{
                      left: position(event.time_s, duration),
                      backgroundColor: EVENT_STYLES[event.type].color,
                    }}
                  />
                ))}
              <div
                data-testid="playhead"
                className="pointer-events-none absolute -inset-y-1 w-0.5 bg-slate-900"
                style={{ left: position(currentTime, duration) }}
              />
            </div>
          </div>
        ))}
      </div>
      <div className="mt-1 ml-[4.5rem] flex justify-between text-xs text-slate-500 tabular-nums">
        <span>0 s</span>
        <span>{formatDuration(duration)}</span>
      </div>
    </div>
  );
}
