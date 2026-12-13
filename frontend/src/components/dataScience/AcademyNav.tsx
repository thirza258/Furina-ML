import { Link, useLocation } from "react-router-dom";

const LINKS = [
  { path: "/app/datascience/academy", label: "Courses" },
  { path: "/app/datascience/academy/labs", label: "Labs" },
  { path: "/app/datascience/academy/progress", label: "Progress & certificates" },
];

export default function AcademyNav() {
  const { pathname } = useLocation();
  return (
    <nav aria-label="Data Science Academy" className="flex flex-wrap gap-x-4 gap-y-1 border-b border-rule pb-3 mb-6 text-small">
      {LINKS.map((link) => {
        const active = link.path === "/app/datascience/academy" ? pathname === link.path : pathname.startsWith(link.path);
        return <Link key={link.path} to={link.path} className={active ? "text-ink font-semibold underline" : "text-ink-muted hover:text-ink"}>{link.label}</Link>;
      })}
      <Link to="/app/courses" className="ml-auto text-ink-muted hover:text-ink">Traditional ML courses →</Link>
    </nav>
  );
}