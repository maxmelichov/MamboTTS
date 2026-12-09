import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { Check, FileAudio, Loader2, Mic, Pencil, Plus, Square, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { cn } from "../../lib/classNames";
import { startRecording, type Recording } from "../../lib/recorder";
import type { DownloadProgress, VoiceItem } from "../../lib/types";
import { Button, Card, CardTitle, FieldLabel, Progress } from "../../components/ui";

/** Only about the first 9 s are read; a recording stops itself a little after. */
const RECORD_LIMIT_SECONDS = 15;

type Source =
  | { kind: "file"; path: string; label: string }
  | { kind: "recording"; audio: Uint8Array; seconds: number };

/**
 * Cloned voices: make one from a recording (a file, or the microphone),
 * rename it, delete it. They join the voice picker under the text and are
 * kept with the app's data, so they survive restarts and model upgrades.
 */
export function VoicesCard({
  voices,
  selected,
  busy,
  ensureModelLoaded,
  onSelect,
  onVoicesChanged,
}: {
  voices: VoiceItem[];
  selected: string;
  busy: boolean;
  ensureModelLoaded: () => Promise<void>;
  onSelect: (id: string) => void;
  /** Reload the catalog; resolves once the picker has it. */
  onVoicesChanged: () => Promise<void>;
}) {
  const custom = voices.filter((voice) => voice.custom);
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [source, setSource] = useState<Source | null>(null);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [level, setLevel] = useState(0);
  const [stage, setStage] = useState<"" | "downloading" | "cloning">("");
  const [download, setDownload] = useState(0);
  const [error, setError] = useState("");
  const [renaming, setRenaming] = useState<{ id: string; name: string } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState("");
  const nameInput = useRef<HTMLInputElement>(null);
  const working = stage !== "";

  useEffect(() => {
    const unlisten = listen<DownloadProgress>("voice_clone_download_progress", (event) => {
      setDownload(Math.round((event.payload.progress ?? 0) * 100));
    });
    return () => {
      unlisten.then((off) => off());
    };
  }, []);

  useEffect(() => {
    if (!recording) return;
    const timer = setInterval(() => {
      const seconds = recording.seconds();
      setRecordSeconds(seconds);
      setLevel(recording.level());
      if (seconds >= RECORD_LIMIT_SECONDS) void stopRecording();
    }, 100);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recording]);

  useEffect(() => () => recording?.cancel(), [recording]);

  function reset() {
    recording?.cancel();
    setRecording(null);
    setCreating(false);
    setName("");
    setSource(null);
    setError("");
    setStage("");
  }

  async function chooseFile() {
    setError("");
    try {
      const path = await open({
        multiple: false,
        directory: false,
        filters: [{ name: "Audio", extensions: ["wav", "mp3", "flac", "ogg", "m4a"] }],
      });
      if (typeof path !== "string") return;
      const label = path.split(/[\\/]/).pop() ?? path;
      setSource({ kind: "file", path, label });
      if (!name.trim()) setName(label.replace(/\.[^.]+$/, "").slice(0, 40));
    } catch (err) {
      setError(String(err));
    }
  }

  async function startMic() {
    setError("");
    setSource(null);
    try {
      setRecordSeconds(0);
      setRecording(await startRecording());
    } catch (err) {
      setError(`The microphone is not available: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function stopRecording() {
    if (!recording) return;
    const seconds = recording.seconds();
    const audio = await recording.stop();
    setRecording(null);
    setSource({ kind: "recording", audio, seconds });
  }

  async function createVoice() {
    if (!source || !name.trim()) return;
    setError("");
    try {
      setStage("downloading");
      setDownload(0);
      await ensureModelLoaded();
      await invoke("prepare_voice_cloning");
      setStage("cloning");
      const item = await invoke<VoiceItem>("clone_voice", {
        request: {
          name: name.trim(),
          path: source.kind === "file" ? source.path : null,
          audio: source.kind === "recording" ? Array.from(source.audio) : null,
          filename: source.kind === "file" ? source.label : "recording.wav",
        },
      });
      await onVoicesChanged();
      onSelect(item.id);
      reset();
    } catch (err) {
      setError(String(err).replace(/^runner request failed \(\d+[^)]*\): /, ""));
      setStage("");
    }
  }

  async function saveRename() {
    if (!renaming) return;
    try {
      await invoke("rename_voice", { id: renaming.id, name: renaming.name.trim() });
      await onVoicesChanged();
      setRenaming(null);
    } catch (err) {
      setError(String(err).replace(/^runner request failed \(\d+[^)]*\): /, ""));
    }
  }

  async function remove(id: string) {
    try {
      await invoke("delete_voice", { id });
      setConfirmDelete("");
      await onVoicesChanged();
    } catch (err) {
      setError(String(err));
    }
  }

  const tooShort = source?.kind === "recording" && source.seconds < 1;

  return (
    <Card className="p-5">
      <CardTitle
        hint="Your own voices, cloned from a short recording."
        action={
          !creating && (
            <Button variant="secondary" onClick={() => { setCreating(true); requestAnimationFrame(() => nameInput.current?.focus()); }} disabled={busy} className="h-8 shrink-0 px-2.5">
              <Plus className="h-3.5 w-3.5" />
              Clone a voice
            </Button>
          )
        }
      >
        Voices
      </CardTitle>

      {custom.length > 0 && (
        <ul className="mt-3 -mx-2 space-y-0.5">
          {custom.map((voice) => (
            <li key={voice.id} className={cn("group flex h-9 items-center gap-2 rounded-lg px-2", voice.id === selected ? "bg-accent" : "hover:bg-accent/60")}>
              {renaming?.id === voice.id ? (
                <form className="flex min-w-0 flex-1 items-center gap-1" onSubmit={(event) => { event.preventDefault(); void saveRename(); }}>
                  <input
                    autoFocus
                    value={renaming.name}
                    maxLength={40}
                    onChange={(event) => setRenaming({ id: voice.id, name: event.currentTarget.value })}
                    onKeyDown={(event) => event.key === "Escape" && setRenaming(null)}
                    aria-label="Voice name"
                    className="h-7 min-w-0 flex-1 rounded-md border border-border bg-white px-2 text-[13px] outline-none focus:border-primary"
                  />
                  <button type="submit" title="Save" className="grid h-7 w-7 place-items-center rounded-md text-secondary hover:bg-white hover:text-primary"><Check className="h-3.5 w-3.5" /></button>
                  <button type="button" title="Cancel" onClick={() => setRenaming(null)} className="grid h-7 w-7 place-items-center rounded-md text-secondary hover:bg-white hover:text-primary"><X className="h-3.5 w-3.5" /></button>
                </form>
              ) : confirmDelete === voice.id ? (
                <>
                  <span className="min-w-0 flex-1 truncate text-[13px] text-primary">Delete “{voice.name}”?</span>
                  <Button variant="ghost" onClick={() => setConfirmDelete("")} className="h-7 px-2 text-[12.5px]">Keep</Button>
                  <Button onClick={() => void remove(voice.id)} className="h-7 bg-danger px-2 text-[12.5px] hover:bg-danger/90">Delete</Button>
                </>
              ) : (
                <>
                  <button type="button" onClick={() => onSelect(voice.id)} disabled={busy} className="min-w-0 flex-1 truncate text-start text-[13px] text-primary disabled:cursor-not-allowed" title="Use this voice">
                    {voice.name}
                    {voice.id === selected && <span className="ms-2 text-[12px] text-muted">in use</span>}
                  </button>
                  <button type="button" title="Rename" aria-label={`Rename ${voice.name}`} onClick={() => setRenaming({ id: voice.id, name: voice.name })} className="grid h-7 w-7 place-items-center rounded-md text-muted opacity-0 transition-opacity hover:bg-white hover:text-primary focus-visible:opacity-100 group-hover:opacity-100">
                    <Pencil className="h-3.5 w-3.5" />
                  </button>
                  <button type="button" title="Delete" aria-label={`Delete ${voice.name}`} onClick={() => setConfirmDelete(voice.id)} disabled={busy} className="grid h-7 w-7 place-items-center rounded-md text-muted opacity-0 transition-opacity hover:bg-white hover:text-danger focus-visible:opacity-100 group-hover:opacity-100">
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
      {custom.length === 0 && !creating && (
        <p className="mt-3 text-[12.5px] text-muted">No cloned voices yet.</p>
      )}

      {creating && (
        <div className="mt-4 space-y-4 border-t border-border pt-4">
          <label className="block space-y-1.5">
            <FieldLabel>Name</FieldLabel>
            <input
              ref={nameInput}
              value={name}
              maxLength={40}
              onChange={(event) => setName(event.currentTarget.value)}
              placeholder="e.g. My voice"
              disabled={working}
              className="h-9 w-full rounded-lg border border-border bg-white px-3 text-[13px] text-primary outline-none placeholder:text-muted focus:border-primary"
            />
          </label>

          <div className="space-y-1.5">
            <FieldLabel>Recording</FieldLabel>
            {recording ? (
              <div className="flex h-9 items-center gap-3 rounded-lg border border-brand bg-brand-soft px-3">
                <span className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-danger" aria-hidden />
                <span className="tabular w-10 text-[13px] text-brand-ink">{recordSeconds.toFixed(1)}s</span>
                <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/70" aria-hidden>
                  <span className="block h-full rounded-full bg-brand-ink/70 transition-[width] duration-100" style={{ width: `${Math.min(100, level * 140)}%` }} />
                </span>
                <button type="button" onClick={() => void stopRecording()} className="flex items-center gap-1.5 text-[13px] font-medium text-brand-ink">
                  <Square className="h-3 w-3 fill-current" /> Stop
                </button>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                <Button variant="secondary" onClick={() => void chooseFile()} disabled={working}>
                  <FileAudio className="h-4 w-4" /> Choose file
                </Button>
                <Button variant="secondary" onClick={() => void startMic()} disabled={working}>
                  <Mic className="h-4 w-4" /> Record
                </Button>
              </div>
            )}
            {source && !recording && (
              <p className="truncate text-[12.5px] text-secondary">
                {source.kind === "file" ? source.label : `Recorded ${source.seconds.toFixed(1)} s`}
                {tooShort && <span className="text-danger"> · too short, record at least 1 s</span>}
              </p>
            )}
          </div>

          <p className="rounded-lg bg-accent px-3 py-2.5 text-[12.5px] leading-[18px] text-secondary">
            Use 8–10 seconds of one person speaking clearly, close to the mic, with no music or echo, in the
            language you will generate. Only the first ~9 s are used, so put the best part first. The clone copies the
            voice and pitch, not the delivery: record it the way it should sound.
          </p>

          {stage && (
            <div className="space-y-1.5" role="status">
              <p className="flex items-center gap-2 text-[12.5px] text-secondary">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                {stage === "downloading"
                  ? download > 0 ? `Downloading the cloning model (136 MB, once) · ${download}%` : "Preparing…"
                  : "Creating the voice…"}
              </p>
              {stage === "downloading" && download > 0 && <Progress value={download} />}
            </div>
          )}
          {error && <p role="alert" className="text-[12.5px] text-danger">{error}</p>}

          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={reset} disabled={working}>Cancel</Button>
            <Button onClick={() => void createVoice()} disabled={!source || !name.trim() || tooShort || working || Boolean(recording)}>
              Create voice
            </Button>
          </div>
        </div>
      )}
      {!creating && error && <p role="alert" className="mt-3 text-[12.5px] text-danger">{error}</p>}
    </Card>
  );
}
