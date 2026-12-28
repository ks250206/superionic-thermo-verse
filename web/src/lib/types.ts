export interface Meta {
  live: boolean;
  world_version: string;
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
  phases: { id: string; atomic: number; log_sigma: number }[];
}

export interface Proposal {
  seq: number;
  experiment: number | null;
  created_at: string;
  formula: string;
  temperature: number | null;
  reason: string;
  status: "ok" | "failed" | "rejected";
  observed: Observed;
  truth: Truth | null;
  elements: string[];
  section: [string, string, string] | null;
}

export interface Experiment extends Proposal {
  experiment: number;
}

export interface RunDocument extends RunSummary {
  note: string;
  noise_sd: number;
  proposals: Proposal[];
}

export type Barycentric = [number, number, number];

export interface SectionDocument {
  members: [string, string, string];
  temperature: number;
  coverage: number;
  regions: { phases: string[]; polygon: Barycentric[] }[];
  compounds: { id: string; log_sigma: number; at: Barycentric }[];
  experiments: { experiment: number; at: Barycentric }[];
}

export const isExperiment = (p: Proposal): p is Experiment => p.experiment !== null;
