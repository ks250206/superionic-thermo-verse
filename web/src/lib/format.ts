/** Split a formula into symbols and counts: Li5.5PS4 -> [Li,5.5][P,][S,4]. */
export function formulaParts(formula: string): { symbol: string; count: string }[] {
  return [...formula.matchAll(/([A-Z][a-z]?)([\d.]*)/g)].map((m) => ({
    symbol: m[1] ?? "",
    count: m[2] ?? "",
  }));
}

/** Plain-text formula with subscript digits, for SVG labels. */
export const subscript = (formula: string): string =>
  formula.replace(/\d/g, (d) => String.fromCharCode(0x2080 + Number(d)));

const KINDS: Record<string, string> = {
  binary: "二元系",
  line: "その他の化合物",
  ortho: "Li₃PS₄ 型",
  lgps: "LGPS 型",
  argyrodite: "アルジロダイト型",
  pyro: "Li₄P₂S₇ 型",
  li7p3s11: "Li₇P₃S₁₁ 型",
  hypo: "Li₄P₂S₆ 型",
  meta: "メタチオ型",
  layered: "層状",
  nasicon: "NASICON 型",
  divalent: "LiZnPS₄ 型",
  halide: "ハライド型",
  antiperovskite: "反ペロブスカイト型",
  liquid: "液相（急冷後はガラス）",
};

/** Phase id ("lgps:Li10GeP2S12", or a bare element) to its parts. */
export function describePhase(id: string): { formula: string; kind: string } {
  const i = id.indexOf(":");
  if (i < 0) return { formula: id, kind: "単体" };
  const kind = id.slice(0, i);
  return { formula: id.slice(i + 1), kind: KINDS[kind] ?? kind };
}

/** Name of a series: a structure type, or one compound ("line:LiAlS2", "S"). */
export function describeSeries(series: string): { text: string; formula: boolean } {
  if (series === "liquid") return { text: "液相", formula: false };
  const kind = KINDS[series];
  return kind
    ? { text: kind, formula: false }
    : { text: describePhase(series).formula, formula: true };
}

export const seriesText = (series: string): string => {
  const d = describeSeries(series);
  return d.formula ? subscript(d.text) : d.text;
};

/** Phase name as an agent sees it. */
export const observedName = (name: string): { text: string; formula: boolean } =>
  name === "amorphous"
    ? { text: "非晶質", formula: false }
    : { text: name, formula: !name.startsWith("unknown") };

export const methodName = (method: string): string =>
  method === "milling" ? "ミリング" : method === "solid_state" ? "固相反応" : "–";

export const worldName = (kind: string): string =>
  kind === "anchored" ? "現実寄り" : kind === "counterfactual" ? "架空" : kind;

/** log10 sigma with a true minus sign. */
export function logSigma(v: number | null | undefined): string {
  if (v === undefined) return "–";
  if (v === null) return "検出限界以下";
  return v.toFixed(2).replace("-", "−");
}

export const SCALE_MIN = -8;
export const SCALE_MAX = -2;
export const SCALE_STEPS = 7;

/** Fixed scale, so a colour means the same conductivity in every view and run. */
export function scaleStep(v: number | null | undefined): number {
  if (v === null || v === undefined) return 0;
  const f = (v - SCALE_MIN) / (SCALE_MAX - SCALE_MIN);
  return Math.min(SCALE_STEPS - 1, Math.max(0, Math.floor(f * SCALE_STEPS)));
}

export const scaleColor = (v: number | null | undefined): string => `var(--seq-${scaleStep(v)})`;
