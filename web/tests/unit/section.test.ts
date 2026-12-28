import { expect, test } from "vite-plus/test";
import { sectionPath, type SectionQuery } from "../../src/lib/api";
import { area, contains, labelPoint, parts } from "../../src/lib/geometry";
import type { Pair } from "../../src/lib/types";

const square = (x: number, y: number, s: number): Pair[] => [
  [x, y],
  [x + s, y],
  [x + s, y + s],
  [x, y + s],
];
// Two separate fields of one region, the first with a hole.
const outline = [square(0, 0, 4), square(1, 1, 2).toReversed(), square(6, 0, 1)];

test("outlines split into filled parts and their holes", () => {
  const p = parts(outline);
  expect(p.map((x) => x.holes.length)).toEqual([1, 0]);
  expect(p.map((x) => area(x.outer))).toEqual([16, 1]);
  expect(contains(outline, [0.5, 0.5])).toBe(true);
  expect(contains(outline, [2, 2])).toBe(false);
});

test("labels sit inside the region", () => {
  const spot = labelPoint(outline)!;
  expect(contains(outline, spot.at)).toBe(true);
});

test("static files are found under the names the exporter gives them", () => {
  const three: SectionQuery = {
    members: ["Li2S", "P2S5", "LiCl"],
    temperature: 800,
    method: "milling",
    experiment: 7,
  };
  const two = { ...three, members: ["Li2S", "P2S5"] };
  expect(sectionPath("r", false, three)).toBe("runs/r/sections/7.json");
  expect(sectionPath("r", false, three, 600)).toBe("runs/r/sections/7-600.json");
  expect(sectionPath("r", false, two)).toBe("runs/r/sections/7-path.json");
  expect(sectionPath("r", false, { ...three, experiment: null })).toBeNull();
  expect(sectionPath("r", true, three, 600)).toBe(
    "runs/r/section.json?method=milling&a=Li2S&b=P2S5&c=LiCl&t=600&coarse=true",
  );
  expect(sectionPath("r", true, two)).toBe("runs/r/section.json?method=milling&a=Li2S&b=P2S5");
});
