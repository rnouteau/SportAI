// ITF tennis court in metres, origin at the centre of the net, y along the court
export const HALF_LENGTH = 11.885;
export const HALF_DOUBLES = 5.485;
export const HALF_SINGLES = 4.115;
export const SERVICE_LINE = 6.4; // distance from the net

/** Inside the singles court (lines included). */
export function isIn(x: number, y: number): boolean {
  return Math.abs(x) <= HALF_SINGLES && Math.abs(y) <= HALF_LENGTH;
}
