import type { EventSummary } from "../api/client";

export type EventType = EventSummary["type"];

/** Same colours as the overlay video and the ball annotator. */
export const EVENT_STYLES: Record<EventType, { label: string; color: string }> = {
  serve: { label: "Serve", color: "#22c55e" },
  hit: { label: "Hit", color: "#f97316" },
  bounce: { label: "Bounce", color: "#e11d48" },
};

/** "Hit P2", "Bounce"... */
export function eventLabel(event: EventSummary): string {
  const player = event.player_id ? ` P${event.player_id}` : "";
  return `${EVENT_STYLES[event.type].label}${player}`;
}
