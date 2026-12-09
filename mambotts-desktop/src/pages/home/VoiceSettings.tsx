import { ChevronDown } from "lucide-react";

import { Card, CardTitle, FieldLabel, selectClass } from "../../components/ui";

const languageLabels: Record<string, string> = {
  auto: "Detect automatically",
  he: "Hebrew",
  en: "English",
  de: "German",
  es: "Spanish",
  it: "Italian",
  ru: "Russian",
};

// Voice and speed sit beside the text and the Generate button, because they
// get changed between takes. What is left here is set once and left alone,
// which is what a sidebar is for.
export function VoiceSettings({
  busy,
  language,
  languages,
  speaker,
  targetSpeaker,
  setLanguage,
  setSpeaker,
  setTargetSpeaker,
}: {
  busy: boolean;
  language: string;
  languages: string[];
  speaker: number;
  targetSpeaker: number;
  setLanguage: (language: string) => void;
  setSpeaker: (speaker: number) => void;
  setTargetSpeaker: (speaker: number) => void;
}) {
  return (
    <Card className="space-y-5 p-5">
      <CardTitle hint="How the text is read. The voice itself is chosen under the text.">Reading</CardTitle>
      <label className="block space-y-1.5">
        <FieldLabel>Language</FieldLabel>
        <span className="relative block">
          <select value={language} onChange={(event) => setLanguage(event.currentTarget.value)} disabled={busy} className={selectClass}>
            {languages.map((item) => (
              <option key={item} value={item}>
                {languageLabels[item] ?? item.toUpperCase()}
              </option>
            ))}
          </select>
          <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
        </span>
      </label>

      <div className="space-y-2.5 border-t border-border pt-4">
        <div>
          <p className="text-[13px] font-medium text-primary">Hebrew speaker context</p>
          <p className="mt-0.5 text-[12.5px] leading-[18px] text-secondary">
            Hints for RenikudPlus when it picks Hebrew forms (gender agreement). They change pronunciation, not the voice.
          </p>
        </div>
        <div className="grid grid-cols-2 gap-2">
          {[
            ["Speaker is", speaker, setSpeaker],
            ["Speaking to", targetSpeaker, setTargetSpeaker],
          ].map(([label, value, setValue]) => (
            <label key={label as string} className="block space-y-1.5">
              <FieldLabel>{label as string}</FieldLabel>
              <span className="relative block">
                <select
                  value={value as number}
                  onChange={(event) => (setValue as (value: number) => void)(Number(event.currentTarget.value))}
                  disabled={busy}
                  className={selectClass}
                >
                  <option value={0}>Unknown</option>
                  <option value={1}>Male</option>
                  <option value={2}>Female</option>
                </select>
                <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
              </span>
            </label>
          ))}
        </div>
      </div>
    </Card>
  );
}
