/**
 * The Data Science workspace context, split from its provider so React Fast
 * Refresh sees a file that exports only a hook.
 */
import { createContext, useContext } from "react";

import type {
  DsDataset,
  DsProject,
  DsProjectDetail,
  DsVersionSummary,
} from "../interface/DataScienceTypes";

export interface DataScienceContextValue {
  projects: DsProject[];
  project: DsProject | null;
  datasets: DsDataset[];
  dataset: DsDataset | null;
  versions: DsVersionSummary[];
  version: DsVersionSummary | null;
  loading: boolean;
  error: string | null;
  refreshProjects: () => Promise<void>;
  refreshWorkspace: () => Promise<void>;
  selectProject: (id: string | null) => Promise<void>;
  selectDataset: (id: string | null, preferredVersion?: string) => Promise<void>;
  selectVersion: (id: string | null) => void;
  setProjectDetail: (detail: DsProjectDetail) => void;
}

export const DataScienceContext = createContext<DataScienceContextValue | null>(null);

export function useDataScience(): DataScienceContextValue {
  const value = useContext(DataScienceContext);
  if (value === null) {
    throw new Error("useDataScience must be used inside a DataScienceProvider.");
  }
  return value;
}