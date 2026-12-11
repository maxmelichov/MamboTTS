import { ChevronDown, Gauge, Sparkles, UserRound } from "lucide-react";
import { CSSProperties } from "react";
import type { VoiceItem } from "../../lib/types";
import { selectClass } from "../../components/ui";

// Decoration only. The bundle decides which voices exist, so anything not
// listed here still renders from its own name rather than disappearing.
// BlueV3 ships these fifteen, all real voices (no aliases), listed here in
// the bundle's order; the picker follows the server's list, which is the
// same. The descriptors say only what is certain about each voice.
const voiceLabels: Record<string, string> = {
  Maya: "Maya · feminine",
  Noa: "Noa · feminine",
  Lily: "Lily · feminine",
  Tamar: "Tamar · feminine",
  Shira: "Shira · feminine",
  Yael: "Yael · feminine",
  Emma: "Emma · feminine",
  Sara: "Sara · feminine",
  Adam: "Adam · masculine",
  Daniel: "Daniel · masculine",
  David: "David · masculine",
  Jonathan: "Jonathan · masculine",
  Ethan: "Ethan · masculine",
  Michael: "Michael · masculine",
  Ariel: "Ariel · masculine",
};

// The slider is bluetts.com's: the engine's speed itself, 0.8 to 1.2, 1.0 until
// someone moves it in every language (BlueV3 v3.0.1: each voice's speed_scale
// already sets its natural pace per language, and multiplies this speed).
export const SPEED_MIN = 0.8;
export const SPEED_MAX = 1.2;
export const SPEED_DEFAULT = 1.0;
export const SPEED_STORAGE_KEY = "speech-speed-engine";

// The Quality slider is bluetts.com's: the step count itself, 5 to 16 in
// steps of 1, 8 by default, named by the site's words for its ranges.
export const STEPS_MIN = 5;
export const STEPS_MAX = 16;
export const STEPS_DEFAULT = 8;
export const STEPS_STORAGE_KEY = "speech-quality-steps";

/// The site's word for a step count: Fast 5-6, Mid 7-9, High 10-12, Best 13-16.
export function qualityLabel(steps: number): string {
  return steps <= 6 ? "Fast" : steps <= 9 ? "Mid" : steps <= 12 ? "High" : "Best";
}

/// A stored step count kept inside the slider's range, or the default.
export function clampSteps(value: unknown): number {
  const steps = Math.round(Number(value));
  if (!Number.isFinite(steps) || steps <= 0) return STEPS_DEFAULT;
  return Math.min(STEPS_MAX, Math.max(STEPS_MIN, steps));
}

/** The name a voice is shown with. */
export function voiceLabel(voice: VoiceItem): string {
  return voice.custom ? voice.name : voiceLabels[voice.id] ?? voice.name;
}

/// The three choices that decide how a take sounds. They sit with the text and
/// the Generate button because they get changed between takes, unlike the
/// language and Hebrew context, which are set once and left alone.
export function GenerationControls({
  busy,
  blueVoice,
  voiceItems,
  speed: chosenSpeed,
  steps,
  setBlueVoice,
  setSpeed,
  setSteps,
}: {
  busy: boolean;
  blueVoice: string;
  voiceItems: VoiceItem[];
  speed: number | null;
  steps: number;
  setBlueVoice: (voice: string) => void;
  setSpeed: (speed: number | null) => void;
  setSteps: (steps: number) => void;
}) {
  const speed = chosenSpeed ?? SPEED_DEFAULT;
  const speedFill = ((speed - SPEED_MIN) / (SPEED_MAX - SPEED_MIN)) * 100;
  const stepsFill = ((steps - STEPS_MIN) / (STEPS_MAX - STEPS_MIN)) * 100;
  const bundled = voiceItems.filter((voice) => !voice.custom);
  const cloned = voiceItems.filter((voice) => voice.custom);
  const pill = "flex h-9 items-center gap-2.5 rounded-lg border border-border bg-white px-3";
  const value = "shrink-0 rounded-md px-1.5 py-0.5 text-[12px] font-medium text-primary transition-colors hover:bg-accent disabled:cursor-not-allowed";

  return (
    <div className="grid gap-2 sm:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)_minmax(0,1fr)]">
      <label className="relative block">
        <span className="sr-only">Voice</span>
        <UserRound className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
        <select
          value={blueVoice}
          onChange={(event) => setBlueVoice(event.currentTarget.value)}
          disabled={busy || voiceItems.length === 0}
          aria-label="Voice"
          className={`${selectClass} pl-9`}
        >
          {voiceItems.length === 0 && <option value="">Loading voices…</option>}
          {cloned.length > 0 ? (
            <>
              <optgroup label="Your voices">
                {cloned.map((voice) => (
                  <option key={voice.id} value={voice.id}>{voiceLabel(voice)}</option>
                ))}
              </optgroup>
              <optgroup label="Built-in voices">
                {bundled.map((voice) => (
                  <option key={voice.id} value={voice.id}>{voiceLabel(voice)}</option>
                ))}
              </optgroup>
            </>
          ) : (
            bundled.map((voice) => (
              <option key={voice.id} value={voice.id}>{voiceLabel(voice)}</option>
            ))
          )}
        </select>
        <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
      </label>

      <div className={pill} title="Quality: more steps sound cleaner and take longer">
        <Sparkles className="h-4 w-4 shrink-0 text-muted" />
        <input
          type="range"
          min={STEPS_MIN}
          max={STEPS_MAX}
          step={1}
          value={steps}
          onChange={(event) => setSteps(Number(event.currentTarget.value))}
          disabled={busy}
          aria-label="Quality"
          aria-valuetext={`${qualityLabel(steps)} (${steps} steps)`}
          className="speed-range min-w-0 flex-1"
          style={{ "--speed-fill": `${stepsFill}%` } as CSSProperties}
        />
        {/* Like the site: the word is shown, screen readers hear "Mid (8 steps)". */}
        <button
          type="button"
          onClick={() => setSteps(STEPS_DEFAULT)}
          disabled={busy}
          title={`${steps} steps · reset to ${STEPS_DEFAULT}`}
          aria-hidden="true"
          tabIndex={-1}
          className={`${value} w-10 text-center`}
        >
          {qualityLabel(steps)}
        </button>
      </div>

      <div className={pill} title="Speed">
        <Gauge className="h-4 w-4 shrink-0 text-muted" />
        {/* The engine re-paces the speech as it generates rather than stretching
            the finished audio, so pitch holds at either end of the range. */}
        <input
          type="range"
          min={SPEED_MIN}
          max={SPEED_MAX}
          step={0.05}
          value={speed}
          onChange={(event) => setSpeed(Number(event.currentTarget.value))}
          disabled={busy}
          aria-label="Speech speed"
          className="speed-range min-w-0 flex-1"
          style={{ "--speed-fill": `${speedFill}%` } as CSSProperties}
        />
        <button type="button" onClick={() => setSpeed(null)} disabled={busy} title="Reset to the natural speed (1.00×)" className={`${value} tabular`}>
          {speed.toFixed(2)}×
        </button>
      </div>
    </div>
  );
}
