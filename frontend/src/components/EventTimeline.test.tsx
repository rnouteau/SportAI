import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ANALYSIS } from "../test/render";
import EventTimeline from "./EventTimeline";

function renderTimeline(currentTime = 0) {
  const onSeek = vi.fn();
  render(
    <EventTimeline
      events={ANALYSIS.events}
      rallies={ANALYSIS.rallies}
      duration={10}
      currentTime={currentTime}
      onSeek={onSeek}
    />,
  );
  return onSeek;
}

describe("EventTimeline", () => {
  it("shows one button per event, placed by its time", () => {
    renderTimeline();
    const buttons = screen.getAllByRole("button");
    expect(buttons).toHaveLength(4);
    expect(screen.getByRole("button", { name: "Hit P2 at 0.8 s" })).toHaveStyle({
      left: "7.6%",
    });
  });

  it("moves the video to an event when it is clicked", () => {
    const onSeek = renderTimeline();
    fireEvent.click(screen.getByRole("button", { name: "Serve P1 at 0.1 s" }));
    expect(onSeek).toHaveBeenCalledWith(0.1);
  });

  it("counts each type and follows the video", () => {
    renderTimeline(5);
    expect(screen.getByText("Bounce: 2")).toBeInTheDocument();
    expect(screen.getByText("Serve: 1")).toBeInTheDocument();
    for (const playhead of screen.getAllByTestId("playhead")) {
      expect(playhead).toHaveStyle({ left: "50%" });
    }
  });
});
