/**
 * The Data Science workspace: which project, dataset and immutable version the
 * Studio pages are working on.
 *
 * Selection is shared across pages because every analysis must name a version.
 * The ids are kept in localStorage for convenience only; the API remains the
 * source of truth, and a stale id falls back to the first visible item.
 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useAuth } from "../context/authContext";
import { DataScienceContext } from "./dataScienceContext";
import { dataScience } from "../services/services";
import type { ApiError } from "../interface/MlTypes";
import type {
  DsDataset,
  DsProject,
  DsProjectDetail,
  DsVersionSummary,
} from "../interface/DataScienceTypes";

const STORAGE_KEY = "furina.datascience.selection.v1";

type Stored = { project?: string | null; dataset?: string | null; version?: string | null };

function readStored(): Stored {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Stored) : {};
  } catch {
    return {};
  }
}

function writeStored(value: Stored): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
  } catch {
    /* private mode or blocked storage: selection still works for this visit */
  }
}

function detail(error: unknown): string {
  const candidate = error as ApiError | undefined;
  if (candidate && typeof candidate.detail === "string") return candidate.detail;
  return error instanceof Error ? error.message : "The Data Science API could not be reached.";
}

export function DataScienceProvider({ children }: { children: React.ReactNode }) {
  const { session } = useAuth();
  const stored = useRef<Stored>(readStored());
  const [projects, setProjects] = useState<DsProject[]>([]);
  const [project, setProject] = useState<DsProject | null>(null);
  const [datasets, setDatasets] = useState<DsDataset[]>([]);
  const [dataset, setDataset] = useState<DsDataset | null>(null);
  const [versions, setVersions] = useState<DsVersionSummary[]>([]);
  const [version, setVersion] = useState<DsVersionSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const persist = useCallback((next: Stored) => {
    stored.current = { ...stored.current, ...next };
    writeStored(stored.current);
  }, []);

  const loadVersions = useCallback(
    async (datasetId: string, preferred?: string | null) => {
      const response = await dataScience.listVersions(datasetId);
      const ordered = [...response.results].sort((a, b) => b.version - a.version);
      setVersions(ordered);
      const chosen = ordered.find((entry) => entry.id === preferred) ?? ordered[0] ?? null;
      setVersion(chosen);
      persist({ version: chosen?.id ?? null });
    },
    [persist]
  );

  const loadProject = useCallback(
    async (projectId: string, preferredDataset?: string | null, preferredVersion?: string | null) => {
      const detail = await dataScience.getProject(projectId);
      setProject(detail.project);
      setDatasets(detail.datasets);
      const chosenDataset =
        detail.datasets.find((entry) => entry.id === preferredDataset) ?? detail.datasets[0] ?? null;
      setDataset(chosenDataset);
      persist({ project: projectId, dataset: chosenDataset?.id ?? null });
      if (chosenDataset) {
        await loadVersions(chosenDataset.id, preferredVersion);
      } else {
        setVersions([]);
        setVersion(null);
        persist({ version: null });
      }
    },
    [loadVersions, persist]
  );

  const refreshProjects = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await dataScience.listProjects();
      setProjects(response.results);
      const preferred =
        response.results.find((entry) => entry.id === stored.current.project) ??
        response.results[0] ??
        null;
      if (preferred) {
        await loadProject(preferred.id, stored.current.dataset, stored.current.version);
      } else {
        setProject(null);
        setDatasets([]);
        setDataset(null);
        setVersions([]);
        setVersion(null);
      }
    } catch (caught) {
      setError(detail(caught));
    } finally {
      setLoading(false);
    }
  }, [loadProject]);

  // Reload when the account changes: anonymous and signed-in projects are
  // different scopes, so carrying a selection across would be a dead link.
  const identity = session?.user?.username ?? "anonymous";
  const previousIdentity = useRef(identity);
  useEffect(() => {
    if (previousIdentity.current !== identity) {
      previousIdentity.current = identity;
      stored.current = {};
      writeStored({});
    }
    void refreshProjects();
  }, [identity, refreshProjects]);

  const refreshWorkspace = useCallback(async () => {
    if (!project) return;
    try {
      await loadProject(project.id, dataset?.id, version?.id);
    } catch (caught) {
      setError(detail(caught));
    }
  }, [dataset?.id, loadProject, project, version?.id]);

  const selectProject = useCallback(
    async (id: string | null) => {
      if (!id) {
        setProject(null);
        setDatasets([]);
        setDataset(null);
        setVersions([]);
        setVersion(null);
        persist({ project: null, dataset: null, version: null });
        return;
      }
      setLoading(true);
      setError(null);
      try {
        await loadProject(id);
      } catch (caught) {
        setError(detail(caught));
      } finally {
        setLoading(false);
      }
    },
    [loadProject, persist]
  );

  const selectDataset = useCallback(
    async (id: string | null, preferredVersion?: string) => {
      if (!id) {
        setDataset(null);
        setVersions([]);
        setVersion(null);
        persist({ dataset: null, version: null });
        return;
      }
      const chosen = datasets.find((entry) => entry.id === id) ?? null;
      setDataset(chosen);
      persist({ dataset: id });
      if (chosen) {
        try {
          await loadVersions(id, preferredVersion);
        } catch (caught) {
          setError(detail(caught));
        }
      }
    },
    [datasets, loadVersions, persist]
  );

  const selectVersion = useCallback(
    (id: string | null) => {
      const chosen = versions.find((entry) => entry.id === id) ?? null;
      setVersion(chosen);
      persist({ version: chosen?.id ?? null });
    },
    [persist, versions]
  );

  const setProjectDetail = useCallback(
    (detailValue: DsProjectDetail) => {
      setProject(detailValue.project);
      setDatasets(detailValue.datasets);
      setProjects((current) => {
        const exists = current.some((entry) => entry.id === detailValue.project.id);
        return exists
          ? current.map((entry) => (entry.id === detailValue.project.id ? detailValue.project : entry))
          : [detailValue.project, ...current];
      });
      const chosen =
        detailValue.datasets.find((entry) => entry.id === dataset?.id) ??
        detailValue.datasets[0] ??
        null;
      setDataset(chosen);
      if (chosen) {
        void loadVersions(chosen.id, version?.id ?? chosen.latest_version?.id);
      }
    },
    [dataset?.id, loadVersions, version?.id]
  );

  const value = useMemo(
    () => ({
      projects,
      project,
      datasets,
      dataset,
      versions,
      version,
      loading,
      error,
      refreshProjects,
      refreshWorkspace,
      selectProject,
      selectDataset,
      selectVersion,
      setProjectDetail,
    }),
    [
      projects,
      project,
      datasets,
      dataset,
      versions,
      version,
      loading,
      error,
      refreshProjects,
      refreshWorkspace,
      selectProject,
      selectDataset,
      selectVersion,
      setProjectDetail,
    ]
  );

  return <DataScienceContext.Provider value={value}>{children}</DataScienceContext.Provider>;
}
