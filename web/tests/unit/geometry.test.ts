import { expect, test } from "vite-plus/test";
import { place, placeLabels, runningBest, ticks, triangle } from "../../src/lib/geometry";

test("end members sit on the corners and mixtures inside", () => {
  const t = triangle(400, 30, 20, 30);
  expect(place(t, [1, 0, 0])).toEqual(t.corners[0]);
  expect(place(t, [0, 0, 2])).toEqual(t.corners[2]);
  const middle = place(t, [1, 1, 1]);
  expect(middle.x).toBeCloseTo(200);
  expect(middle.y).toBeLessThan(t.corners[0].y);
  expect(middle.y).toBeGreaterThan(t.corners[2].y);
});

test("labels never overlap and the first one wins", () => {
  const at = { x: 100, y: 100, text: "Li6PS5Cl" };
  const bounds = { x: 0, y: 0, w: 300, h: 200 };
  const labels = placeLabels(
    Array.from({ length: 9 }, () => at),
    [],
    bounds,
  );
  expect(labels.length).toBeGreaterThan(0);
  expect(labels.length).toBeLessThan(9);
  expect(new Set(labels.map((l) => `${l.x},${l.y}`)).size).toBe(labels.length);
  expect(placeLabels([at], [], { x: 0, y: 0, w: 50, h: 50 })).toEqual([]);
});

test("ticks", () => {
  expect(ticks(-7, -2, 7)).toEqual([-7, -6, -5, -4, -3, -2]);
  expect(ticks(1, 20, 5)).toEqual([5, 10, 15, 20]);
});

test("running best skips failures", () => {
  expect(runningBest([null, -5, -6, null, -3])).toEqual([null, -5, -5, -5, -3]);
});
