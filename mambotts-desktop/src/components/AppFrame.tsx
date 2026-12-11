import { ReactNode } from "react";
import { ModelBundle } from "../lib/types";

export function AppFrame({ children }: { bundle: ModelBundle | null; children: ReactNode }) {
  return (
    <main className="min-h-screen bg-background px-6 py-5 text-primary sm:px-10 sm:py-6">
      <div className="mx-auto flex w-full justify-center">{children}</div>
    </main>
  );
}
