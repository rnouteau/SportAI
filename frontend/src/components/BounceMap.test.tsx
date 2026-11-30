import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ANALYSIS } from "../test/render";
import BounceMap from "./BounceMap";

describe("BounceMap", () => {
  it("draws the bounces with a court position, in and out", () => {
    render(<BounceMap events={ANALYSIS.events} />);
    expect(screen.getByRole("img", { name: "Court with 2 bounces" })).toBeInTheDocument();
    expect(screen.getByText(/2 bounces: 1 in, 1 out/)).toBeInTheDocument();
  });

  it("ignores bounces without court position and the shots", () => {
    render(<BounceMap events={[{ frame: 3, time_s: 0.1, type: "bounce" }, ANALYSIS.events[0]]} />);
    expect(screen.getByRole("img", { name: "Court with 0 bounces" })).toBeInTheDocument();
  });

});
