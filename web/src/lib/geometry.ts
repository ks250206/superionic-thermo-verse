import type { Pair } from "./types";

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

export function place(t: Triangle, w: readonly number[]): Point {
  const [a, b, c] = t.corners;
  const [u = 0, v = 0, z = 0] = w;
  const s = u + v + z;
  return {
    x: (u * a.x + v * b.x + z * c.x) / s,
    y: (u * a.y + v * b.y + z * c.y) / s,
  };
}

export function area(loop: readonly Pair[]): number {
  let sum = 0;
  loop.forEach(([x, y], i) => {
    const [u, v] = loop[(i + 1) % loop.length]!;
    sum += x * v - u * y;
  });
  return sum / 2;
}

export function contains(loops: readonly (readonly Pair[])[], [px, py]: Pair): boolean {
  let inside = false;
  for (const loop of loops)
    loop.forEach(([x, y], i) => {
      const [u, v] = loop[(i + 1) % loop.length]!;
      if (y > py !== v > py && px < x + ((py - y) / (v - y)) * (u - x)) inside = !inside;
    });
  return inside;
}

/** Split an outline into filled parts: outer loops run counter-clockwise, holes the other way. */
export function parts(outline: readonly Pair[][]): { outer: Pair[]; holes: Pair[][] }[] {
  const out = outline.filter((l) => area(l) > 0).map((outer) => ({ outer, holes: [] as Pair[][] }));
  const bySize = out.toSorted((a, b) => area(a.outer) - area(b.outer));
  for (const hole of outline.filter((l) => area(l) < 0))
    bySize.find((p) => contains([p.outer], middle(hole)))?.holes.push(hole);
  return out;
}

const middle = (loop: readonly Pair[]): Pair => {
  // The middle of an edge cannot coincide with a corner that touches the outer loop.
  const [a, b] = [loop[0]!, loop[1]!];
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
};

/** The best of a few interior points for a label: far from the sides of the region. */
export function labelPoint(outline: readonly Pair[][]): { at: Pair; width: number } | null {
  const ys = outline.flat().map((p) => p[1]);
  const [lo, hi] = [Math.min(...ys), Math.max(...ys)];
  let best: { at: Pair; width: number } | null = null;
  for (const f of [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8]) {
    const y = lo + f * (hi - lo);
    const xs = outline
      .flatMap((loop) =>
        loop.flatMap(([x, v], i) => {
          const [u, w] = loop[(i + 1) % loop.length]!;
          return v > y !== w > y ? [x + ((y - v) / (w - v)) * (u - x)] : [];
        }),
      )
      .toSorted((a, b) => a - b);
    for (let i = 0; i + 1 < xs.length; i += 2) {
      const width = xs[i + 1]! - xs[i]!;
      if (!best || width > 1.15 * best.width) best = { at: [(xs[i]! + xs[i + 1]!) / 2, y], width };
    }
  }
  return best;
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
