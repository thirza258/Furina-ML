import { useCallback } from "react";
import { useTranslation } from "react-i18next";

/**
 * The `navigation.*` key for each tool. The routing keys ("Landing Page",
 * "DS Academy", …) are what App.tsx switches on and must not change; only
 * what is printed is translated.
 */
const NAVIGATION_KEYS: Record<string, string> = {
  "Landing Page": "navigation.overview",
  "Dashboard": "navigation.dashboard",
  "Data Preprocessing": "navigation.dataPreprocessing",
  "Data Training": "navigation.dataTraining",
  "Model Evaluation": "navigation.modelEvaluation",
  "Experiments": "navigation.experiments",
  "Model Registry": "navigation.modelRegistry",
  "Deployments": "navigation.deployments",
  "Courses": "navigation.courses",
  "DS Dashboard": "navigation.studioOverview",
  "DS Projects": "navigation.projects",
  "Data Explorer": "navigation.dataExplorer",
  "EDA Workspace": "navigation.edaWorkspace",
  "Statistical Workbench": "navigation.statisticalWorkbench",
  "Visualization Studio": "navigation.visualizationStudio",
  "Data Wrangling": "navigation.dataWrangling",
  "Python Lab": "navigation.pythonLab",
  "DS Reports": "navigation.reports",
  "DS Experiments": "navigation.experiments",
  "DS Academy": "navigation.academy",
  "DS Labs": "navigation.labs",
  "DS Progress": "navigation.progress",
  "About Us": "navigation.about",
};

/** Returns a function giving a tool's display name in the current language. */
export function useToolLabel(): (tool: string) => string {
  const { t } = useTranslation();
  return useCallback(
    (tool: string) => {
      const key = NAVIGATION_KEYS[tool];
      return key ? t(key) : tool;
    },
    [t]
  );
}
