import { describe, expect, it } from "vitest";
import { isIn } from "./court";

describe("isIn", () => {
  it("uses the singles lines, lines included", () => {
    expect(isIn(4.1, 11.8)).toBe(true);
    expect(isIn(-4.115, -11.885)).toBe(true);
    expect(isIn(4.2, 0)).toBe(false); // in the doubles alley
    expect(isIn(0, -12)).toBe(false); // behind the near baseline
  });
});
