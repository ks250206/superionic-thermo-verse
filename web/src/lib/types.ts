export interface Meta {
  live: boolean;
  world_version: string;
  /** Layers of the composition-temperature prism, K. */
  prism_temperatures: number[];
}

export interface RunSummary {
  id: string;
  created_at: string;
  agent: string;
  budget: number;
  used: number;
  rejected: number;
  best_seen: number | null;
  truth: { world: string; best: number | null };
}

export interface Observed {
  rejected?: string;
  outcome?: "ok" | "failed";
  /** null: below the detection limit. Missing: no sample. */
  log_sigma?: number | null;
  phases?: { name: string; percent: number }[];
}

export interface Truth {
  log_sigma: number;
  phases: { id: string; series?: string; atomic: number; log_sigma: number }[];
}

export type Method = "solid_state" | "milling";

export interface Proposal {
  seq: number;
  experiment: number | null;
  created_at: string;
  formula: string;
  temperature: number | null;
  method: Method | "";
  reason: string;
  status: "ok" | "failed" | "rejected";
  observed: Observed;
  truth: Truth | null;
  elements: string[];
  /** End members of the prepared ternary and composition-temperature sections. */
  section: string[] | null;
  path: string[] | null;
}

export interface Experiment extends Proposal {
  experiment: number;
}

export interface RunDocument extends RunSummary {
  note: string;
  noise_sd: number;
  proposals: Proposal[];
}

export type Pair = [number, number];

export interface SectionDocument {
  /** Three: a triangle at one temperature. Two: composition against temperature. */
  members: string[];
  temperatures: Pair;
  method: Method;
  /**
   * Closed outlines, to be filled by the even-odd rule. Points are the fractions
   * of the second and third member, or of the second member and the temperature.
   */
  regions: { phases: string[]; outline: Pair[][] }[];
  compounds: { series: string; log_sigma: number; at: number[] }[];
  experiments: { experiment: number; at: number[]; temperature: number; method: Method }[];
}

export const isExperiment = (p: Proposal): p is Experiment => p.experiment !== null;
