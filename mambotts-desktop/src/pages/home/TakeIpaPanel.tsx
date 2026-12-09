import { Check, Copy, PencilLine } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { cn } from "../../lib/classNames";
import type { SpokenChunk } from "../../lib/types";
import { Button, Card, CardTitle } from "../../components/ui";

const languageNames: Record<string, string> = {
  he: "Hebrew",
  en: "English",
  es: "Spanish",
  de: "German",
  it: "Italian",
  ru: "Russian",
};

/** The take's IPA as one editable text: a chunk a paragraph, so sending it back is cut the same way. */
export function joinTakeIpa(chunks: SpokenChunk[]): string {
  return chunks.map((chunk) => chunk.phonemes).join("\n\n");
}

function clock(seconds: number) {
  const s = Math.max(0, seconds);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}

/**
 * The IPA the model actually read for the current take, chunk by chunk, as
 * the server streamed it with the audio. It is tied to this take: nothing is
 * phonemized again to show it, and it stays until the next Generate. The
 * chunk being heard is marked; clicking one plays from it.
 */
export function TakeIpaPanel({
  chunks,
  generating,
  currentTime,
  onSeek,
  onEdit,
  editing,
}: {
  chunks: SpokenChunk[];
  generating: boolean;
  currentTime: number;
  onSeek: (seconds: number) => void;
  /** Put this IPA in the editor's IPA tab to change it and generate again. */
  onEdit: () => void;
  /** True while the IPA tab already holds exactly this take's IPA. */
  editing: boolean;
}) {
  const [copied, setCopied] = useState(false);
  const listRef = useRef<HTMLOListElement>(null);
  const spans = useMemo(() => {
    let start = 0;
    return chunks.map((chunk) => {
      const length = chunk.samples / (chunk.sample_rate || 44100);
      const span = { start, end: start + length };
      start += length;
      return span;
    });
  }, [chunks]);
  const active = spans.findIndex((span) => currentTime >= span.start && currentTime < span.end);
  const languages = [...new Set(chunks.map((chunk) => languageNames[chunk.language] ?? chunk.language))];

  useEffect(() => {
    if (active < 0) return;
    const row = listRef.current?.children[active] as HTMLElement | undefined;
    row?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [active]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(joinTakeIpa(chunks));
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      // Clipboard can be unavailable; the text is selectable as well.
    }
  }

  return (
    <Card className="p-5" aria-live="polite">
      <CardTitle
        hint={
          generating && chunks.length === 0
            ? "Appears here as each part is spoken."
            : `What the model read for this take · ${chunks.length} ${chunks.length === 1 ? "part" : "parts"} · ${languages.join(", ")}`
        }
        action={
          <div className="flex shrink-0 items-center gap-1">
            <Button variant="ghost" onClick={copy} disabled={!chunks.length} className="h-8 px-2.5" title="Copy the IPA">
              {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
              {copied ? "Copied" : "Copy"}
            </Button>
            <Button
              variant="secondary"
              onClick={onEdit}
              disabled={!chunks.length || generating}
              className="h-8 px-2.5"
              title="Open this IPA in the IPA tab to fix a word and generate again"
            >
              <PencilLine className="h-3.5 w-3.5" />
              {editing ? "In IPA tab" : "Edit IPA"}
            </Button>
          </div>
        }
      >
        IPA
      </CardTitle>
      {chunks.length > 0 && (
        <ol ref={listRef} className="mt-4 max-h-[320px] space-y-1 overflow-y-auto pr-1">
          {chunks.map((chunk, index) => (
            <li key={index}>
              <button
                type="button"
                onClick={() => onSeek(spans[index].start)}
                title="Play from here"
                aria-current={index === active ? "true" : undefined}
                className={cn(
                  "group grid w-full grid-cols-[52px_1fr] items-baseline gap-3 rounded-lg px-3 py-2 text-start transition-colors",
                  index === active ? "bg-brand-soft" : "hover:bg-accent",
                )}
              >
                <span className={cn("tabular text-[12px]", index === active ? "text-brand-ink" : "text-muted")}>{clock(spans[index].start)}</span>
                <span dir="ltr" lang={`${chunk.language}-fonipa`} className="ipa select-text text-[15px] leading-[22px] text-primary">
                  {chunk.phonemes}
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </Card>
  );
}
