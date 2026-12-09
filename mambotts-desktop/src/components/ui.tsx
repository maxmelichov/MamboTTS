import { motion } from "framer-motion";
import { AlertCircle } from "lucide-react";
import { ComponentProps, ReactNode } from "react";
import mambottsLogo from "../assets/mambotts-mark.png";
import { cn } from "../lib/classNames";

type ButtonVariant = "primary" | "secondary" | "ghost" | "outline";

export function Button({ className, variant = "primary", ...props }: ComponentProps<"button"> & { variant?: ButtonVariant }) {
  return (
    <button
      className={cn(
        "inline-flex h-9 items-center justify-center gap-2 rounded-lg px-3.5 text-[13px] font-medium cursor-pointer transition-[background-color,border-color,color,transform] duration-150 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-45 disabled:active:scale-100",
        variant === "primary" && "bg-primary text-white hover:bg-black",
        variant === "secondary" && "border border-border bg-white text-primary hover:border-muted/60 hover:bg-background",
        variant === "outline" && "border border-border bg-white text-primary hover:border-primary",
        variant === "ghost" && "bg-transparent text-secondary hover:bg-accent hover:text-primary",
        className,
      )}
      {...props}
    />
  );
}

/** The one container: a white sheet with a hairline border and a soft, offset shadow. */
export function Card({ className, ...props }: ComponentProps<"div">) {
  return <div className={cn("rounded-xl border border-border bg-white shadow-md", className)} {...props} />;
}

/** A card's own heading, with an optional quiet line under it. */
export function CardTitle({ children, hint, action, className }: { children: ReactNode; hint?: ReactNode; action?: ReactNode; className?: string }) {
  return (
    <div className={cn("flex items-start justify-between gap-3", className)}>
      <div className="min-w-0">
        <h2 className="text-[14px] font-semibold leading-5 text-primary">{children}</h2>
        {hint && <p className="mt-0.5 text-[12.5px] leading-[18px] text-secondary">{hint}</p>}
      </div>
      {action}
    </div>
  );
}

/** A form label: what the control is, in sentence case. */
export function FieldLabel({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={cn("block text-[12.5px] font-medium text-secondary", className)}>{children}</span>;
}

export function Progress({ value }: { value: number }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-accent">
      <motion.div
        className="h-full bg-primary"
        initial={false}
        animate={{ width: `${Math.max(0, Math.min(100, value))}%` }}
        transition={{ duration: 0.2, ease: "easeOut" }}
      />
    </div>
  );
}

export function Brand({ className }: { className?: string }) {
  return (
    <div className={cn("inline-flex h-9 items-center gap-2 text-[15px] font-semibold tracking-[-0.01em] text-primary", className)}>
      <img src={mambottsLogo} alt="" className="h-6 w-6 shrink-0" />
      <span>MamboTTS</span>
    </div>
  );
}

export function LogoMark({ className }: { className?: string }) {
  return <img src={mambottsLogo} alt="" className={cn("shrink-0", className)} />;
}

/** Kept for the pages that still use it; a quiet sentence-case label, not a tracked caps kicker. */
export function Eyebrow({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={cn("mb-2 block text-[12.5px] font-medium text-secondary", className)}>{children}</span>;
}

export function ErrorBlock({ children, className, title = "Something went wrong" }: { children: ReactNode; className?: string; title?: string }) {
  return (
    <div role="alert" className={cn("flex gap-3 rounded-xl border border-red-200 bg-red-50/60 p-4 text-[13px] text-red-900", className)}>
      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-danger" />
      <div className="min-w-0 overflow-auto">
        <p className="mb-1 font-semibold">{title}</p>
        <pre className="whitespace-pre-wrap break-words font-sans text-red-900/80">{children}</pre>
      </div>
    </div>
  );
}

/** A native select drawn like the other controls (macOS otherwise draws its own grey stepper box). */
export const selectClass =
  "h-9 w-full cursor-pointer appearance-none rounded-lg border border-border bg-white pl-3 pr-8 text-[13px] text-primary outline-none transition-colors hover:border-muted/60 focus-visible:border-primary focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50";
