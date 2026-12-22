import { Activity, BarChart3, Cpu, LayoutDashboard, Map, Radio, TrendingUp } from "lucide-react";
import { NavLink } from "react-router-dom";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", Icon: LayoutDashboard },
  { to: "/monitor", label: "Traffic Monitor", Icon: Map },
  { to: "/intelligence", label: "Intelligence", Icon: BarChart3 },
  { to: "/forecasting", label: "Forecasting", Icon: TrendingUp },
  { to: "/sensors", label: "Sensors", Icon: Radio },
  { to: "/models", label: "Models", Icon: Cpu },
];

export function Sidebar() {
  return (
    <aside className="flex w-full shrink-0 flex-col border-b border-zinc-800 bg-zinc-950 md:w-60 md:border-r md:border-b-0">
      <div className="flex items-center gap-2.5 border-b border-zinc-800 px-5 py-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-600/20 text-sky-400">
          <Activity className="h-4 w-4" aria-hidden="true" />
        </div>
        <div>
          <p className="text-sm font-semibold tracking-tight text-zinc-100">Urban Intelligence</p>
          <p className="text-[11px] text-zinc-400">Traffic Forecasting</p>
        </div>
      </div>

      <nav aria-label="Main navigation" className="flex gap-1 overflow-x-auto p-3 md:flex-col">
        {NAV_ITEMS.map(({ to, label, Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              `flex items-center gap-2.5 whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                isActive
                  ? "bg-zinc-800 text-zinc-100"
                  : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
              }`
            }
          >
            <Icon className="h-4 w-4" aria-hidden="true" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="mt-auto hidden border-t border-zinc-800 p-4 text-[11px] text-zinc-500 md:block">
        Historical replay only (METR-LA, 2012). Not live traffic.
      </div>
    </aside>
  );
}
