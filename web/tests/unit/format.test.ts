import { expect, test } from "vite-plus/test";
import {
  describePhase,
  formulaParts,
  logSigma,
  observedName,
  SCALE_STEPS,
  scaleStep,
  seriesText,
  subscript,
} from "../../src/lib/format";

test("formulas", () => {
  expect(formulaParts("Li5.5PS4.5Cl1.5")).toEqual([
    { symbol: "Li", count: "5.5" },
    { symbol: "P", count: "" },
    { symbol: "S", count: "4.5" },
    { symbol: "Cl", count: "1.5" },
  ]);
  expect(subscript("Li10GeP2S12")).toBe("Li₁₀GeP₂S₁₂");
});

test("phases", () => {
  expect(describePhase("lgps:Li10GeP2S12")).toEqual({ formula: "Li10GeP2S12", kind: "LGPS 型" });
  expect(describePhase("S")).toEqual({ formula: "S", kind: "単体" });
});

test("conductivity text separates missing from below the limit", () => {
  expect(logSigma(-2.345)).toBe("−2.35");
  expect(logSigma(null)).toBe("検出限界以下");
  expect(logSigma(undefined)).toBe("–");
});

test("colour scale is monotonic and clamped", () => {
  const steps = [-12, -8, -7, -6, -5, -4, -3, -2, -1].map(scaleStep);
  expect(steps).toEqual(steps.toSorted((a, b) => a - b));
  expect(steps[0]).toBe(0);
  expect(steps.at(-1)).toBe(SCALE_STEPS - 1);
  expect(scaleStep(null)).toBe(0);
});

test("series and observed names", () => {
  expect(seriesText("lgps")).toBe("LGPS 型");
  expect(seriesText("liquid")).toBe("液相");
  expect(seriesText("line:LiAlS2")).toBe("LiAlS₂");
  expect(seriesText("S")).toBe("S");
  expect(observedName("amorphous")).toEqual({ text: "非晶質", formula: false });
  expect(observedName("unknown-01").formula).toBe(false);
  expect(observedName("Li2S").formula).toBe(true);
});
