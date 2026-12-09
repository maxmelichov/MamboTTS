import { motion } from "framer-motion";
import { Loader2 } from "lucide-react";
import { CreateStep } from "../lib/types";
import { Card } from "./ui";

export function CreateStatus({ step, status }: { step: CreateStep; status: string }) {
  const steps: Array<[CreateStep, string]> = [
    ["starting", "Initializing"],
    ["loading", "Loading Models"],
    ["creating", "Generating"],
  ];
  const activeIndex = steps.findIndex(([key]) => key === step);

  return (
    <Card className="p-4" role="status" aria-live="polite">
      <div className="flex items-center gap-3">
        <Loader2 className="h-4 w-4 shrink-0 animate-spin text-primary" />
        <div className="min-w-0 flex-1">
          <p className="text-[13px] font-medium text-primary">{status}</p>
          <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-accent">
            <motion.div
              className="h-full bg-primary"
              initial={{ width: "0%" }}
              animate={{ width: `${((activeIndex + 1) / steps.length) * 100}%` }}
              transition={{ type: "spring", bounce: 0, duration: 0.5 }}
            />
          </div>
        </div>
      </div>
    </Card>
  );
}
