/**
 * Routing, and the workbench shell.
 *
 * Two things live at the top level: the public page at `/`, which has no
 * chrome because none of it means anything before a dataset exists, and the
 * workbench at `/app`, which has all of it.
 *
 * Inside the workbench the URL is the source of truth for which tool is
 * showing, rather than a `useState` in this file. That is what makes each step
 * deep-linkable and makes the browser's back button behave: switching tools is
 * a navigation, so going back returns you to the previous tool instead of
 * dropping you out of the app entirely.
 */
import { lazy, Suspense, useCallback, useEffect } from 'react';
import { Navigate, Route, Routes, useLocation, useNavigate, useParams } from 'react-router-dom';

import AboutPage from './pages/AboutPage';
import AccountPage from './pages/AccountPage';
import Dashboard from './pages/Dashboard';
import HomePage from './pages/HomePage';
import LandingPage from './pages/LandingPage';
import LegalPage from './pages/LegalPage';
import DataPreprocessing from './pages/traditionalMl/DataPreprocessing';
import DataTraining from './pages/traditionalMl/DataTraining';
import EvaluationReport from './pages/traditionalMl/ModelEvaluation';
import Experiments from './pages/Experiments';
import Models from './pages/Models';
import Deployments from './pages/Deployments';
import DataScienceDashboard from './pages/dataScience/DataScienceDashboard';
import DataScienceProjects from './pages/dataScience/DataScienceProjects';
import DataExplorer from './pages/dataScience/DataExplorer';
import EDAWorkspace from './pages/dataScience/EDAWorkspace';
import StatisticalWorkbench from './pages/dataScience/StatisticalWorkbench';
import VisualizationStudio from './pages/dataScience/VisualizationStudio';
import DataWrangling from './pages/dataScience/DataWrangling';
import PythonLab from './pages/dataScience/PythonLab';
import DataScienceReports from './pages/dataScience/DataScienceReports';
import DataScienceExperiments from './pages/dataScience/DataScienceExperiments';
import AcademyHome from './pages/dataScience/AcademyHome';
import AcademyCourse from './pages/dataScience/AcademyCourse';
import AcademyLessonPage from './pages/dataScience/AcademyLesson';
import AcademyLabs from './pages/dataScience/AcademyLabs';
import AcademyProgress from './pages/dataScience/AcademyProgress';

import AssistantFab from './components/AssistantFab';
import NavBar from './components/NavBar';
import Sidebar from './components/Sidebar';
import AuthProvider from './context/AuthProvider';
import { DataScienceProvider } from './context/DataScienceProvider';
import WorkspaceProvider from './context/WorkspaceProvider';

const CoursesPage = lazy(() => import('./pages/CoursesPage'));

/**
 * The tool names the sidebar and the pages pass around, paired with the path
 * each one lives at. The names are the contract — `goToTool("Data Training")`
 * is called from several pages — so a typo here is a dead link.
 */
const TOOL_ROUTES: { tool: string; path: string }[] = [
  { tool: 'Landing Page', path: '/app' },
  { tool: 'Dashboard', path: '/app/dashboard' },
  { tool: 'Data Preprocessing', path: '/app/preprocessing' },
  { tool: 'Data Training', path: '/app/training' },
  { tool: 'Model Evaluation', path: '/app/evaluation' },
  { tool: 'Experiments', path: '/app/experiments' },
  { tool: 'Model Registry', path: '/app/models' },
  { tool: 'Deployments', path: '/app/deployments' },
  { tool: 'Courses', path: '/app/courses' },
  { tool: 'DS Dashboard', path: '/app/datascience' },
  { tool: 'DS Projects', path: '/app/datascience/projects' },
  { tool: 'Data Explorer', path: '/app/datascience/explorer' },
  { tool: 'EDA Workspace', path: '/app/datascience/eda' },
  { tool: 'Statistical Workbench', path: '/app/datascience/statistics' },
  { tool: 'Visualization Studio', path: '/app/datascience/visualization' },
  { tool: 'Data Wrangling', path: '/app/datascience/wrangling' },
  { tool: 'Python Lab', path: '/app/datascience/python-lab' },
  { tool: 'DS Reports', path: '/app/datascience/reports' },
  { tool: 'DS Experiments', path: '/app/datascience/experiments' },
  { tool: 'DS Academy', path: '/app/datascience/academy' },
  { tool: 'DS Labs', path: '/app/datascience/academy/labs' },
  { tool: 'DS Progress', path: '/app/datascience/academy/progress' },
  { tool: 'About Us', path: '/about' },
  { tool: 'Sign in', path: '/login' },
  { tool: 'Create account', path: '/register' },
];

const PATH_FOR_TOOL = new Map(TOOL_ROUTES.map(({ tool, path }) => [tool, path]));
const TOOL_FOR_PATH = new Map(TOOL_ROUTES.map(({ tool, path }) => [path, tool]));

const DEFAULT_TOOL = 'Landing Page';

function pathForTool(tool: string): string {
  return PATH_FOR_TOOL.get(tool) ?? '/app';
}

/** The chrome: top bar, tool sidebar, and whichever tool the URL names. */
function Workbench() {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const { courseId, lessonId } = useParams();

  // The workbench is a fixed viewport shell with its own scroll areas. Body-
  // level siblings (notably third-party ad wrappers injected after #root)
  // would otherwise add document height below the shell and let the whole app
  // scroll into blank paper. The flag also lets the landing page keep normal
  // document scrolling.
  useEffect(() => {
    document.body.dataset.workbench = 'true';
    return () => {
      delete document.body.dataset.workbench;
    };
  }, []);

  // Trailing slashes are the one variation worth absorbing: /app/training/
  // and /app/training have to mean the same thing.
  const normalized =
    pathname.length > 1 && pathname.endsWith('/')
      ? pathname.slice(0, -1)
      : pathname;
  const selectedTool = normalized.startsWith('/app/datascience/academy/courses/')
    ? 'DS Academy'
    : normalized.startsWith('/app/datascience/academy/labs/')
      ? 'DS Labs'
      : normalized.startsWith('/app/courses/')
        ? 'Courses'
        : TOOL_FOR_PATH.get(normalized) ?? DEFAULT_TOOL;

  const handleToolSelection = useCallback(
    (tool: string) => {
      navigate(pathForTool(tool));
    },
    [navigate]
  );

  const renderSelectedPage = () => {
    switch (selectedTool) {
      case 'Data Preprocessing':
        return <DataPreprocessing />;
      case 'Data Training':
        return <DataTraining />;
      case 'Model Evaluation':
        return <EvaluationReport />;
      case 'Experiments':
        return <Experiments />;
      case 'Model Registry':
        return <Models />;
      case 'Deployments':
        return <Deployments />;
      case 'Courses':
        return <Suspense fallback={<p className="p-8" role="status">Loading courses…</p>}><CoursesPage /></Suspense>;
      case 'DS Dashboard':
        return <DataScienceDashboard />;
      case 'DS Projects':
        return <DataScienceProjects />;
      case 'Data Explorer':
        return <DataExplorer />;
      case 'EDA Workspace':
        return <EDAWorkspace />;
      case 'Statistical Workbench':
        return <StatisticalWorkbench />;
      case 'Visualization Studio':
        return <VisualizationStudio />;
      case 'Data Wrangling':
        return <DataWrangling />;
      case 'Python Lab':
        return <PythonLab />;
      case 'DS Reports':
        return <DataScienceReports />;
      case 'DS Experiments':
        return <DataScienceExperiments />;
      case 'DS Academy':
        return lessonId && courseId
          ? <AcademyLessonPage />
          : courseId
            ? <AcademyCourse />
            : <AcademyHome />;
      case 'DS Labs':
        return <AcademyLabs />;
      case 'DS Progress':
        return <AcademyProgress />;
      case 'Dashboard':
        return <Dashboard />;
      case 'About Us':
        return <AboutPage />;
      case 'Sign in':
        return <AccountPage mode="login" />;
      case 'Create account':
        return <AccountPage mode="register" />;
      case 'Landing Page':
      default:
        return <LandingPage />;
    }
  };

  return (
    <div className="h-dvh flex flex-col bg-paper">
      <NavBar selectedTool={selectedTool} />
      <div className="flex flex-col md:flex-row flex-grow overflow-hidden">
        <Sidebar
          selectedTool={selectedTool}
          setSelectedTool={handleToolSelection}
        />
        <main className="flex-grow min-w-0 min-h-0 overflow-y-auto">
          {/* A cap on the measure: full-bleed panels on a wide monitor put
              120 characters on a line, which nobody reads. */}
          <div className="mx-auto max-w-7xl">{renderSelectedPage()}</div>
        </main>
      </div>
      {/* Sits above the whole workbench so it is reachable from every tool. */}
      <AssistantFab tool={selectedTool} />
    </div>
  );
}

function App() {
  const navigate = useNavigate();

  // The provider sits above the routes so a dataset survives a trip out to the
  // public page and back; if it were inside Workbench, every navigation would
  // remount it and re-run the restore.
  const goToTool = useCallback(
    (tool: string) => {
      navigate(pathForTool(tool));
    },
    [navigate]
  );

  return (
    <AuthProvider>
      <DataScienceProvider>
        <WorkspaceProvider onNavigate={goToTool}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/privacy" element={<LegalPage />} />
            <Route path="/terms" element={<LegalPage />} />
            <Route path="/app" element={<Workbench />} />
            <Route path="/app/dashboard" element={<Workbench />} />
            <Route path="/app/preprocessing" element={<Workbench />} />
            <Route path="/app/training" element={<Workbench />} />
            <Route path="/app/evaluation" element={<Workbench />} />
            <Route path="/app/experiments" element={<Workbench />} />
            <Route path="/app/models" element={<Workbench />} />
            <Route path="/app/deployments" element={<Workbench />} />
            <Route path="/app/courses" element={<Workbench />} />
            <Route path="/app/courses/:courseId" element={<Workbench />} />
            <Route path="/app/courses/:courseId/:lessonId" element={<Workbench />} />
            <Route path="/app/datascience" element={<Workbench />} />
            <Route path="/app/datascience/projects" element={<Workbench />} />
            <Route path="/app/datascience/explorer" element={<Workbench />} />
            <Route path="/app/datascience/eda" element={<Workbench />} />
            <Route path="/app/datascience/statistics" element={<Workbench />} />
            <Route path="/app/datascience/visualization" element={<Workbench />} />
            <Route path="/app/datascience/wrangling" element={<Workbench />} />
            <Route path="/app/datascience/python-lab" element={<Workbench />} />
            <Route path="/app/datascience/reports" element={<Workbench />} />
            <Route path="/app/datascience/experiments" element={<Workbench />} />
            <Route path="/app/datascience/academy" element={<Workbench />} />
            <Route path="/app/datascience/academy/labs" element={<Workbench />} />
            <Route path="/app/datascience/academy/labs/:labId" element={<Workbench />} />
            <Route path="/app/datascience/academy/progress" element={<Workbench />} />
            <Route path="/app/datascience/academy/courses/:courseId" element={<Workbench />} />
            <Route path="/app/datascience/academy/courses/:courseId/:lessonId" element={<Workbench />} />
            <Route path="/about" element={<Workbench />} />
            <Route path="/login" element={<Workbench />} />
            <Route path="/register" element={<Workbench />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </WorkspaceProvider>
      </DataScienceProvider>
    </AuthProvider>
  );
}

export default App;
