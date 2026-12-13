/**
 * Lesson-check progress for the Data Science Academy.
 *
 * The Traditional ML catalogue validates keys against its static course list;
 * Data Science courses come from the API, so this hook accepts any well-formed
 * `course-id/lesson-id` key. Signed in, keys are saved to the account through
 * the same `/api/progress/` endpoint; signed out, they stay in this browser.
 */
import { useCallback, useEffect, useState } from "react";

import { useAuth } from "../context/authContext";
import services from "../services/services";
import type { ApiError } from "../interface/MlTypes";

const STORAGE_KEY = "furina.datascience.progress.v1";
const KEY_PATTERN = /^[a-z0-9]+(?:-[a-z0-9]+)*\/[a-z0-9]+(?:-[a-z0-9]+)*$/;

function valid(key: string): boolean {
  return KEY_PATTERN.test(key) && key.length <= 170;
}

function read(): string[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed)
      ? [...new Set(parsed.filter((key): key is string => typeof key === "string" && valid(key)))]
      : [];
  } catch {
    return [];
  }
}

function write(keys: string[]): boolean {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(keys));
    return true;
  } catch {
    return false;
  }
}

function errorDetail(error: unknown): string {
  return (error as ApiError)?.detail ?? "Progress could not be saved to your account.";
}

export function useAcademyProgress() {
  const { session } = useAuth();
  const username = session?.authenticated ? session.user?.username ?? null : null;
  const [local, setLocal] = useState<string[]>(read);
  const [account, setAccount] = useState<string[] | null>(null);
  const [canPersist, setCanPersist] = useState(true);
  const [syncError, setSyncError] = useState<string | null>(null);

  useEffect(() => {
    if (!username) {
      setAccount(null);
      setLocal(read());
      return;
    }
    let cancelled = false;
    void (async () => {
      try {
        const pending = read().filter(valid);
        const saved = pending.length
          ? await services.saveProgress(pending)
          : await services.progress();
        if (pending.length && cancelled === false) write([]);
        if (!cancelled) {
          setAccount(saved.completed.filter(valid));
          setLocal([]);
          setSyncError(null);
        }
      } catch (error) {
        if (!cancelled) setSyncError(errorDetail(error));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [username]);

  const completeLesson = useCallback(
    (key: string) => {
      if (!valid(key)) return;
      if (username) {
        if (account?.includes(key)) return;
        setAccount((previous) => [...(previous ?? []), key]);
        services.saveProgress([key]).then(
          () => setSyncError(null),
          (error: unknown) => setSyncError(errorDetail(error))
        );
        return;
      }
      if (local.includes(key)) return;
      const next = [...local, key];
      setCanPersist(write(next));
      setLocal(next);
    },
    [account, local, username]
  );

  return {
    completed: username ? account ?? [] : local,
    canPersist,
    username,
    syncError,
    completeLesson,
  };
}