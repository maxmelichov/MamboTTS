import { getVersion } from "@tauri-apps/api/app";
import { AudioLines, Bot, Settings } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import type { ModelBundle } from "../lib/types";
import { cn } from "../lib/classNames";
import { Brand } from "./ui";

type Workspace = "studio" | "api";

export function StudioHeader({ bundle }: { bundle: ModelBundle | null }) {
  return <WorkspaceHeader bundle={bundle} active="studio" />;
}

export function WorkspaceHeader({ bundle, active }: { bundle: ModelBundle | null; active: Workspace }) {
  const [appVersion, setAppVersion] = useState("");

  useEffect(() => {
    getVersion().then(setAppVersion).catch(() => undefined);
  }, []);

  // The app version and the model version are different things, and the badge
  // used to show the model's as soon as one loaded, which hid the app's for
  // the whole of normal use. Nobody could tell which build they were running.
  const modelVersion = bundle?.version.split("-").pop();

  return (
    <header className="flex h-14 items-center justify-between">
      <div className="flex items-center gap-6">
        <Brand />
        <MainNav active={active} />
      </div>
      <div className="flex items-center gap-3">
        <span className="tabular text-[12px] text-muted">
          {appVersion && `v${appVersion}`}
          {appVersion && modelVersion && " · "}
          {modelVersion && `model ${modelVersion}`}
        </span>
        <Link
          to="/settings"
          title="Settings"
          aria-label="Settings"
          className="flex h-8 w-8 items-center justify-center rounded-lg text-secondary transition-colors hover:bg-accent hover:text-primary"
        >
          <Settings className="h-4 w-4" />
        </Link>
      </div>
    </header>
  );
}

function MainNav({ active }: { active: Workspace }) {
  const items = [
    { id: "studio", label: "Studio", to: "/home", icon: AudioLines },
    { id: "api", label: "API", to: "/agents", icon: Bot },
  ] as const;

  return (
    <nav className="flex items-center gap-1" aria-label="Workspace">
      {items.map((item) => {
        const Icon = item.icon;
        const isActive = active === item.id;
        return (
          <Link
            key={item.id}
            to={item.to}
            aria-current={isActive ? "page" : undefined}
            className={cn(
              "flex h-8 items-center gap-1.5 rounded-lg px-3 text-[13px] font-medium transition-colors",
              isActive ? "bg-white text-primary shadow-sm ring-1 ring-border" : "text-secondary hover:bg-accent hover:text-primary",
            )}
          >
            <Icon className="h-4 w-4" />
            {item.label}
          </Link>
        );
      })}
    </nav>
  );
}
