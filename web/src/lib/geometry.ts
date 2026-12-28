import type { Barycentric } from "./types";

export interface Point {
  x: number;
  y: number;
}

export interface Triangle {
  width: number;
  height: number;
  /** Corners for the first, second and third end member. */
  corners: [Point, Point, Point];
}

/** First member bottom left, second bottom right, third at the top. */
export function triangle(width: number, padX: number, padTop: number, padBottom: number): Triangle {
  const side = width - 2 * padX;
  const rise = (side * Math.sqrt(3)) / 2;
  const base = padTop + rise;
  return {
    width,
    height: base + padBottom,
    corners: [
      { x: padX, y: base },
      { x: padX + side, y: base },
      { x: padX + side / 2, y: padTop },
    ],
  };
}

export function place(t: Triangle, w: Barycentric): Point {
  const [a, b, c] = t.corners;
  const s = w[0] + w[1] + w[2];
  return {
    x: (w[0] * a.x + w[1] * b.x + w[2] * c.x) / s,
    y: (w[0] * a.y + w[1] * b.y + w[2] * c.y) / s,
  };
}

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Label extends Point {
  text: string;
  anchor: "start" | "middle" | "end";
}

const overlaps = (a: Box, b: Box) =>
  a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

/**
 * Greedy label placement: earlier items win, and a label that fits nowhere is
 * dropped (the table and the tooltip still name it).
 */
export function placeLabels(
  items: readonly (Point & { text: string })[],
  obstacles: readonly Box[],
  bounds: Box,
  charWidth = 6.4,
  lineHeight = 13,
  gap = 11,
): Label[] {
  const taken = [...obstacles];
  const out: Label[] = [];
  for (const item of items) {
    const w = item.text.length * charWidth;
    const options: (Label & { box: Box })[] = [
      { dx: gap, dy: 4, anchor: "start" as const, left: gap },
      { dx: -gap, dy: 4, anchor: "end" as const, left: -gap - w },
      { dx: 0, dy: -gap - 1, anchor: "middle" as const, left: -w / 2 },
      { dx: 0, dy: gap + 9, anchor: "middle" as const, left: -w / 2 },
    ].map((o) => ({
      text: item.text,
      x: item.x + o.dx,
      y: item.y + o.dy,
      anchor: o.anchor,
      box: { x: item.x + o.left, y: item.y + o.dy - lineHeight + 3, w, h: lineHeight },
    }));
    const fit = options.find(
      ({ box }) =>
        box.x >= bounds.x &&
        box.y >= bounds.y &&
        box.x + box.w <= bounds.x + bounds.w &&
        box.y + box.h <= bounds.y + bounds.h &&
        !taken.some((t) => overlaps(t, box)),
    );
    if (!fit) continue;
    taken.push(fit.box);
    out.push({ text: fit.text, x: fit.x, y: fit.y, anchor: fit.anchor });
  }
  return out;
}

/** Whole-number ticks covering [lo, hi] with at most `max` steps. */
export function ticks(lo: number, hi: number, max: number): number[] {
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((s) => (hi - lo) / s <= max) ?? 2000;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
  return out;
}

/** Best value so far after each entry; null entries carry the last best on. */
export function runningBest(values: readonly (number | null)[]): (number | null)[] {
  let best: number | null = null;
  return values.map((v) => {
    if (v !== null && (best === null || v > best)) best = v;
    return best;
  });
}
