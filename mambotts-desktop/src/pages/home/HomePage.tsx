import { Channel, convertFileSrc, invoke } from "@tauri-apps/api/core";
import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import { useNavigate } from "react-router-dom";
import type { EditorInputSource, ModelBundle, RunnerInfo, SpokenChunk, StudioState, VoiceItem } from "../../lib/types";
import { AppFrame } from "../../components/AppFrame";
import { CreateStatus } from "../../components/CreateStatus";
import { HebrewG2pUpgrade } from "../../components/HebrewG2pUpgrade";
import { ErrorBlock } from "../../components/ui";
import { WaveformPlayer } from "../../components/WaveformPlayer";
import { StudioHeader } from "../../components/WorkspaceHeader";
import { EditorCard, type EditorTab } from "./EditorCard";
import { TakeIpaPanel, joinTakeIpa } from "./TakeIpaPanel";
import { VoicesCard } from "./VoicesCard";
import { SPEED_STORAGE_KEY, STEPS_STORAGE_KEY, clampSteps } from "./GenerationControls";
import { VoiceSettings } from "./VoiceSettings";

const PRONUNCIATION_KEY = "editor-pronunciation";

/** bluetts.com's default voice, Shira, when the bundle has it; else its first. */
const DEFAULT_VOICE = "Shira";
function defaultVoice(voiceIds: string[]): string {
  return voiceIds.includes(DEFAULT_VOICE) ? DEFAULT_VOICE : voiceIds[0];
}
/**
 * Every voice with its name. Servers from before voice cloning only list
 * ids, which are the names there.
 */
async function fetchVoices(): Promise<VoiceItem[]> {
  try {
    const items = await invoke<VoiceItem[]>("get_voice_items");
    if (items.length) return items;
  } catch {
    // Fall back to the plain list below.
  }
  const ids = await invoke<string[]>("get_voices");
  return ids.map((id) => ({ id, name: id, custom: false }));
}

/** The two per-layer switches this one setting replaced. */
const RETIRED_LAYER_KEYS = ["editor-layer-diacritics", "editor-layer-phonemes"];

/**
 * The pronunciation layers (Niqqud and IPA) stay off until someone turns them
 * on, then stay as they were left. Someone who had either of the old separate
 * switches on finds the combined one on.
 */
function readPronunciationEnabled(): boolean {
  try {
    const stored = localStorage.getItem(PRONUNCIATION_KEY);
    if (stored !== null) return stored === "on";
    const migrated = RETIRED_LAYER_KEYS.some((key) => localStorage.getItem(key) === "on");
    storePronunciationEnabled(migrated);
    return migrated;
  } catch {
    return false;
  }
}

function storePronunciationEnabled(enabled: boolean) {
  try {
    localStorage.setItem(PRONUNCIATION_KEY, enabled ? "on" : "off");
    RETIRED_LAYER_KEYS.forEach((key) => localStorage.removeItem(key));
  } catch {
    // Storage can be unavailable; the switch still applies for this session.
  }
}

type PageProps = {
  bundle: ModelBundle | null;
  setBundle: (bundle: ModelBundle) => void;
};

/** What the `synthesize` command resolves with. */
type SpeechResult = {
  path: string;
  /** Chunks sent over the channel; playback is complete once all of them arrived. */
  chunks: number;
};

/** The rejection text of a synthesis stopped with `cancel_synthesis`. */
const SYNTHESIS_CANCELLED = "synthesis cancelled";

/** How long to wait for chunk messages still in flight after the command returns. */
const CHUNK_DRAIN_TIMEOUT_MS = 5000;

type HomePageProps = PageProps & {
  studio: StudioState;
  setStudio: Dispatch<SetStateAction<StudioState>>;
};

export function HomePage({ bundle, setBundle, studio, setStudio }: HomePageProps) {
  const navigate = useNavigate();
  const { text, phonemes, diacritics, diacriticsSource, languages, language, blueVoice, blueVoiceIds, voiceItems, speaker, targetSpeaker, speed, steps, audioPath, streamChunkUrls, takeChunks, takeInput, generation, audioAutoplayPending, step, status, busy, error } = studio;
  // The take's IPA and niqqud, exactly as the server produced them with the
  // audio. They fill the IPA and Niqqud tabs as the take arrives, and stay
  // tied to it until the next Generate; nothing is phonemized again to show them.
  const takeIpa = useMemo(() => joinTakeIpa(takeChunks), [takeChunks]);
  const [takeNiqqud, setTakeNiqqud] = useState("");
  const [playhead, setPlayhead] = useState(0);
  const playerControl = useRef<{ seek: (seconds: number) => void } | null>(null);
  const [requestedTab, setRequestedTab] = useState<{ tab: EditorTab; nonce: number } | null>(null);
  const loadingLanguagesRef = useRef(false);
  const [pronunciationEnabled, setPronunciationState] = useState(readPronunciationEnabled);
  function setPronunciationEnabled(enabled: boolean) {
    storePronunciationEnabled(enabled);
    setPronunciationState(enabled);
  }
  const [stopping, setStopping] = useState(false);
  // The take in flight: its cancel id, whether Stop was pressed, and whether
  // the synthesize command has been sent (only then is there anything to cancel).
  const synthesisIdRef = useRef("");
  const stopRequestedRef = useRef(false);
  const synthesizeSentRef = useRef(false);
  const activeGenerationRef = useRef(generation);
  // How many of the current take's sources the mounted player has decoded.
  const decodedCountRef = useRef(0);

  const audioSrc = useMemo(() => (audioPath ? convertFileSrc(audioPath) : ""), [audioPath]);
  // Prefer the streamed chunks (available first, identical audio) and fall back
  // to the finalized WAV once the chunks are released or were never streamed.
  const playerSources = useMemo(
    () => (streamChunkUrls.length ? streamChunkUrls : audioSrc ? [audioSrc] : []),
    [streamChunkUrls, audioSrc],
  );
  const updateStudio = (patch: Partial<StudioState>) => setStudio((current) => ({ ...current, ...patch }));
  const isHebrew = language === "he" || (language === "auto" && /[֐-׿]/.test(text));
  // Niqqud and IPA are opt-in layers behind one switch. Switched off, they
  // keep their content for when they come back, but are never spoken.
  const diacriticsEnabled = pronunciationEnabled && isHebrew;
  const phonemesEnabled = pronunciationEnabled;
  // Vocalized text only counts while it still matches the plain text it came
  // from; after the text is edited it is kept for reference but not spoken.
  const diacriticsStale = Boolean(diacritics) && diacriticsSource !== text;
  const vocalized = diacriticsEnabled && !diacriticsStale && diacritics.trim() ? diacritics : "";
  // Generate sends the most refined enabled layer present: edited IPA, then
  // vocalized Hebrew (RenikudPlus honors typed niqqud), then the plain text.
  const inputSource: EditorInputSource = phonemesEnabled && phonemes.trim() ? "phonemes" : vocalized ? "diacritics" : "text";
  const synthesisInput = inputSource === "phonemes" ? phonemes : inputSource === "diacritics" ? vocalized : text;

  // Streamed chunks live in memory as blob URLs, never on disk. Once the
  // finished WAV exists and the player has decoded every chunk, the chunks are
  // released: the player keeps its decoded audio, and a later remount plays
  // the finished file instead.
  const releaseChunksIfDone = useCallback(() => {
    setStudio((current) => {
      if (!current.audioPath || current.streamChunkUrls.length === 0) return current;
      if (decodedCountRef.current < current.streamChunkUrls.length) return current;
      current.streamChunkUrls.forEach((url) => URL.revokeObjectURL(url));
      return { ...current, streamChunkUrls: [] };
    });
  }, [setStudio]);

  useEffect(() => {
    releaseChunksIfDone();
  }, [audioPath, releaseChunksIfDone]);

  const handleSourcesDecoded = useCallback((count: number) => {
    decodedCountRef.current = count;
    releaseChunksIfDone();
  }, [releaseChunksIfDone]);

  useEffect(() => {
    if (!bundle?.installed || busy || loadingLanguagesRef.current) return;
    if (languages.length > 1 && blueVoiceIds.length > 0) return;
    const currentBundle = bundle;
    loadingLanguagesRef.current = true;

    async function loadLanguages() {
      try {
        await invoke<RunnerInfo>("start_runner");
        await invoke("load_model", {
          request: {
            runtime: currentBundle.runtime,
            model_path: currentBundle.model_path,
            renikud_path: currentBundle.renikud_path,
            speaker,
            target_speaker: targetSpeaker,
          },
        });
        const supportedLanguages = await invoke<string[]>("get_languages");
        const nextStudio: Partial<StudioState> = {};
        if (supportedLanguages.length) nextStudio.languages = supportedLanguages;
        try {
          const items = await fetchVoices();
          const voiceIds = items.map((voice) => voice.id);
          if (voiceIds.length) {
            nextStudio.blueVoiceIds = voiceIds;
            nextStudio.voiceItems = items;
            // The loaded bundle owns the catalog. A voice held over from an
            // older bundle has to give way, or synthesis fails on a name the
            // engine has never heard of.
            if (!voiceIds.includes(blueVoice)) nextStudio.blueVoice = defaultVoice(voiceIds);
          }
        } catch {
          // Voice IDs improve the picker, but language loading should still succeed without them.
        }
        if (Object.keys(nextStudio).length) updateStudio(nextStudio);
      } catch {
        updateStudio({ languages: ["auto"] });
      } finally {
        loadingLanguagesRef.current = false;
      }
    }

    loadLanguages();
  }, [bundle, busy, languages.length, blueVoiceIds.length]);

  async function ensureModelLoaded() {
    const current = bundle ?? (await invoke<ModelBundle>("get_model_bundle_for_runtime", { runtime: "blue" }));
    if (!current.installed) throw new Error("Install the Blue model before using phonemes.");
    await invoke<RunnerInfo>("start_runner");
    await invoke("load_model", {
      request: {
        runtime: current.runtime,
        model_path: current.model_path,
        renikud_path: current.renikud_path,
        speaker,
        target_speaker: targetSpeaker,
      },
    });
  }

  /**
   * IPA derives from the vocalized Hebrew when there is some, so the niqqud
   * edits carry through. `freshVocalized` is niqqud produced in the same step,
   * which this render's state has not caught up with yet.
   */
  async function convertToPhonemes(freshVocalized?: string) {
    if (!text.trim()) return;
    await ensureModelLoaded();
    const pointed = freshVocalized || vocalized;
    const output = await invoke<string>("phonemize", {
      request: { input: pointed || text, language },
    });
    updateStudio({ phonemes: output });
  }

  /** Vocalizes the text and resolves with the vocalized version. */
  async function addDiacritics(keepPhonemes = false): Promise<string> {
    if (!text.trim()) return "";
    await ensureModelLoaded();
    const source = text;
    const output = await invoke<string>("diacritize", { request: { input: source, language: "he" } });
    // Fresh niqqud normally clears the IPA, which then follows it; the last
    // take's IPA is kept when only the niqqud was missing.
    updateStudio(keepPhonemes ? { diacritics: output, diacriticsSource: source } : { diacritics: output, diacriticsSource: source, phonemes: "" });
    return output;
  }

  /** Reload the voice catalog after a clone, rename or delete. */
  async function reloadVoices() {
    const items = await fetchVoices();
    const ids = items.map((voice) => voice.id);
    setStudio((current) => ({
      ...current,
      voiceItems: items,
      blueVoiceIds: ids,
      blueVoice: ids.includes(current.blueVoice) ? current.blueVoice : defaultVoice(ids),
    }));
  }

  async function createVoice() {
    const current = bundle ?? (await invoke<ModelBundle>("get_model_bundle_for_runtime", { runtime: "blue" }));
    setBundle(current);
    if (!current.installed) {
      navigate("/onboard", { replace: true });
      return;
    }
    const input = synthesisInput;
    const inputIsPhonemes = inputSource === "phonemes";
    if (!input.trim()) {
      updateStudio({ status: "Input text required." });
      return;
    }

    const takeGeneration = generation + 1;
    const synthesisId = crypto.randomUUID();
    activeGenerationRef.current = takeGeneration;
    synthesisIdRef.current = synthesisId;
    stopRequestedRef.current = false;
    synthesizeSentRef.current = false;
    decodedCountRef.current = 0;
    setStopping(false);
    const wantNiqqud = pronunciationEnabled && isHebrew && inputSource === "text";
    const previousIpa = takeIpa;
    const previousNiqqud = takeNiqqud;
    setTakeNiqqud("");
    setPlayhead(0);
    setStudio((current) => {
      current.streamChunkUrls.forEach((url) => URL.revokeObjectURL(url));
      // The layers the previous take filled in (and nobody edited since) go
      // with it, so they never show a reading this take did not use.
      const staleIpa = !inputIsPhonemes && Boolean(previousIpa) && current.phonemes === previousIpa;
      const staleNiqqud = wantNiqqud && Boolean(previousNiqqud) && current.diacritics === previousNiqqud;
      return {
        ...current,
        busy: true,
        error: "",
        audioPath: "",
        streamChunkUrls: [],
        takeChunks: [],
        takeInput: { input, source: inputSource, voice: current.blueVoice },
        phonemes: staleIpa ? "" : current.phonemes,
        diacritics: staleNiqqud ? "" : current.diacritics,
        diacriticsSource: staleNiqqud ? "" : current.diacriticsSource,
        generation: takeGeneration,
        audioAutoplayPending: false,
      };
    });
    const throwIfStopped = () => {
      if (stopRequestedRef.current) throw new Error(SYNTHESIS_CANCELLED);
    };
    try {
      updateStudio({ step: "starting", status: "Starting the engine…" });
      await invoke<RunnerInfo>("start_runner");
      throwIfStopped();

      updateStudio({ step: "loading", status: "Loading the model…" });
      await invoke("load_model", {
        request: {
          runtime: current.runtime,
          model_path: current.model_path,
          renikud_path: current.renikud_path,
          speaker,
          target_speaker: targetSpeaker,
        },
      });

      throwIfStopped();
      const supportedLanguages = await invoke<string[]>("get_languages");
      const nextStudio: Partial<StudioState> = { languages: supportedLanguages.length ? supportedLanguages : ["auto"] };
      try {
        const items = await fetchVoices();
        const voiceIds = items.map((voice) => voice.id);
        if (voiceIds.length) {
          nextStudio.blueVoiceIds = voiceIds;
          nextStudio.voiceItems = items;
          if (!voiceIds.includes(blueVoice)) nextStudio.blueVoice = defaultVoice(voiceIds);
        }
      } catch {
        // Keep synthesis usable even if voice listing is unavailable.
      }
      updateStudio(nextStudio);
      // State from updateStudio is not readable until the next render, so the
      // reconciled voice has to come from nextStudio the same way the language
      // below does.
      const synthesisVoice = nextStudio.blueVoice ?? blueVoice;
      const selectedLanguage = supportedLanguages.includes(language) ? language : "auto";
      if (selectedLanguage !== language) updateStudio({ language: "auto" });
      // IPA has no script to detect. The last take's own IPA is read in the
      // language it was spoken in; other IPA in the language of the text.
      const synthesisLanguage = inputIsPhonemes && input === takeIpa && takeChunks[0]
        ? takeChunks[0].language
        : inputIsPhonemes && selectedLanguage === "auto"
          ? (/[֐-׿]/.test(text) ? "he" : /[\u0400-\u04ff]/.test(text) ? "ru" : "en")
          : selectedLanguage;

      throwIfStopped();
      updateStudio({ step: "creating", status: "Generating…" });

      // Each chunk arrives as raw WAV bytes while inference runs. Messages can
      // still be in flight when the command resolves, so the take is only
      // complete once as many chunks arrived as the command reports.
      let received = 0;
      let expected = Number.POSITIVE_INFINITY;
      let markAllReceived = () => {};
      const allReceived = new Promise<void>((resolve) => {
        markAllReceived = resolve;
      });
      const onChunk = new Channel<ArrayBuffer | SpokenChunk | { niqqud: string }>();
      onChunk.onmessage = (data) => {
        if (activeGenerationRef.current !== takeGeneration) return;
        if (!(data instanceof ArrayBuffer)) {
          if ("niqqud" in data) {
            // The niqqud of this take, from the same request: it fills the
            // Niqqud tab unless someone has niqqud of their own there.
            const niqqud = data.niqqud;
            setTakeNiqqud(niqqud);
            setStudio((current) =>
              current.diacritics.trim() && current.diacriticsSource === current.text
                ? current
                : { ...current, diacritics: niqqud, diacriticsSource: current.text },
            );
            return;
          }
          // What the chunk about to play was. Its IPA goes into the IPA tab
          // as it arrives, unless the tab holds IPA someone typed.
          const info = data;
          setStudio((current) => {
            const before = joinTakeIpa(current.takeChunks);
            const takeChunks = [...current.takeChunks, info];
            const own = current.phonemes.trim() && current.phonemes !== before;
            return { ...current, takeChunks, phonemes: own ? current.phonemes : joinTakeIpa(takeChunks) };
          });
          return;
        }
        const url = URL.createObjectURL(new Blob([data], { type: "audio/wav" }));
        received += 1;
        setStudio((current) => ({
          ...current,
          streamChunkUrls: [...current.streamChunkUrls, url],
          audioAutoplayPending: true,
          status: "Generating · playing as it arrives",
        }));
        if (received >= expected) markAllReceived();
      };

      synthesizeSentRef.current = true;
      const result = await invoke<SpeechResult>("synthesize", {
        request: {
          input,
          voice: synthesisVoice || undefined,
          language: synthesisLanguage,
          input_is_phonemes: inputIsPhonemes,
          // Unset: the server uses the language's default, as the site does.
          speed: speed ?? undefined,
          // The Quality slider's step count, always sent, as the site does.
          steps,
          // With Niqqud & IPA on, the take brings its niqqud along.
          niqqud: wantNiqqud,
          synthesis_id: synthesisId,
        },
        onChunk,
      });
      expected = result.chunks;
      if (received >= expected) markAllReceived();
      await Promise.race([
        allReceived,
        new Promise((resolve) => setTimeout(resolve, CHUNK_DRAIN_TIMEOUT_MS)),
      ]);
      // The chunk playlist stays until the player has decoded all of it;
      // clearing it here would reset the timeline and cut off playback.
      updateStudio({
        audioPath: result.path,
        audioAutoplayPending: false,
        step: "done",
        status: "Generation complete.",
      });
    } catch (err) {
      if (stopRequestedRef.current || String(err).includes(SYNTHESIS_CANCELLED)) {
        updateStudio({ step: "idle", error: "", status: "Generation stopped." });
      } else {
        updateStudio({ step: "idle", error: String(err), status: "Generation failed." });
      }
    } finally {
      synthesisIdRef.current = "";
      synthesizeSentRef.current = false;
      setStopping(false);
      updateStudio({ busy: false });
    }
  }

  async function stopVoice() {
    if (!busy || stopRequestedRef.current) return;
    stopRequestedRef.current = true;
    setStopping(true);
    updateStudio({ status: "Stopping..." });
    // Before the synthesize command is sent, the steps above notice the flag
    // on their own. After it, the command has to be told.
    if (synthesizeSentRef.current && synthesisIdRef.current) {
      try {
        await invoke("cancel_synthesis", { synthesisId: synthesisIdRef.current });
      } catch {
        // The synthesis may have finished in the meantime; nothing to stop.
      }
    }
  }

  // Settings that change the reading clear IPA someone converted earlier, but
  // never the take's own IPA: that stays with its audio until the next take.
  const keepTakeIpa = (current: StudioState) => (current.phonemes === takeIpa ? current.phonemes : "");
  const takeVoice = takeInput ? voiceItems.find((voice) => voice.id === takeInput.voice) : undefined;
  const takeSourceLabel = takeInput?.source === "phonemes" ? "IPA" : takeInput?.source === "diacritics" ? "niqqud" : "text";

  return (
    <AppFrame bundle={bundle}>
      <div className="w-full max-w-[1180px]">
        <StudioHeader bundle={bundle} />
        <div className="mt-5 grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
          <div className="min-w-0 space-y-4">
            <EditorCard
              busy={busy}
              text={text}
              setText={(nextText) => setStudio((current) => ({ ...current, text: nextText, phonemes: "" }))}
              language={language}
              isHebrew={isHebrew}
              pronunciationEnabled={pronunciationEnabled}
              setPronunciationEnabled={setPronunciationEnabled}
              inputSource={inputSource}
              synthesisInput={synthesisInput}
              diacritics={diacritics}
              diacriticsStale={diacriticsStale}
              setDiacritics={(nextDiacritics) => updateStudio({ diacritics: nextDiacritics, phonemes: "" })}
              clearDiacritics={() => updateStudio({ diacritics: "", diacriticsSource: "", phonemes: "" })}
              addDiacritics={addDiacritics}
              phonemes={phonemes}
              setPhonemes={(nextPhonemes) => updateStudio({ phonemes: nextPhonemes })}
              convertToPhonemes={convertToPhonemes}
              createVoice={createVoice}
              stopVoice={stopVoice}
              stopping={stopping}
              blueVoice={blueVoice}
              voiceItems={voiceItems}
              takeIpa={takeIpa}
              takeNiqqud={takeNiqqud}
              requestedTab={requestedTab}
              speed={speed}
              setBlueVoice={(nextVoice) => updateStudio({ blueVoice: nextVoice })}
              setSpeed={(nextSpeed) => {
                if (nextSpeed === null) localStorage.removeItem(SPEED_STORAGE_KEY);
                else localStorage.setItem(SPEED_STORAGE_KEY, String(nextSpeed));
                updateStudio({ speed: nextSpeed });
              }}
              steps={steps}
              setSteps={(nextSteps) => {
                const clamped = clampSteps(nextSteps);
                try {
                  localStorage.setItem(STEPS_STORAGE_KEY, String(clamped));
                } catch {
                  // Storage can be unavailable; the slider still applies for this session.
                }
                updateStudio({ steps: clamped });
              }}
            />

            <AnimatePresence>
              {playerSources.length > 0 && (
                <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 4 }} transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}>
                  <WaveformPlayer
                    sources={playerSources}
                    sessionKey={generation}
                    onSourcesDecoded={handleSourcesDecoded}
                    downloadPath={audioPath}
                    complete={Boolean(audioPath) || !busy}
                    filename={(audioPath || "generated-audio.wav").split(/[\\/]/).pop() || "generated-audio.wav"}
                    autoPlayOnce={audioAutoplayPending}
                    onAutoPlayConsumed={() => updateStudio({ audioAutoplayPending: false })}
                    onTimeUpdate={setPlayhead}
                    controlRef={playerControl}
                    subtitle={takeInput ? `${takeVoice?.name ?? takeInput.voice ?? "Default voice"} · from the ${takeSourceLabel}${busy ? " · generating…" : ""}` : undefined}
                  />
                </motion.div>
              )}
            </AnimatePresence>

            {(takeChunks.length > 0 || (busy && step === "creating")) && (
              <TakeIpaPanel
                chunks={takeChunks}
                generating={busy}
                currentTime={playhead}
                onSeek={(seconds) => playerControl.current?.seek(seconds)}
                editing={pronunciationEnabled && phonemes === takeIpa}
                onEdit={() => {
                  // The take's IPA is already in the IPA layer (it was filled
                  // as the take arrived); this only shows it.
                  if (!pronunciationEnabled) setPronunciationEnabled(true);
                  setStudio((current) => ({ ...current, phonemes: joinTakeIpa(current.takeChunks) }));
                  setRequestedTab({ tab: "phonemes", nonce: Date.now() });
                  window.scrollTo({ top: 0, behavior: "smooth" });
                }}
              />
            )}
          </div>

          <aside className="space-y-4">
            <HebrewG2pUpgrade bundle={bundle} />
            <AnimatePresence>
              {busy && (
                <motion.div initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.18 }}>
                  <CreateStatus step={step} status={status} />
                </motion.div>
              )}
            </AnimatePresence>
            {error && <ErrorBlock className="mt-0" title="Generation failed">{error}</ErrorBlock>}
            <VoicesCard
              voices={voiceItems}
              selected={blueVoice}
              busy={busy}
              ensureModelLoaded={ensureModelLoaded}
              onSelect={(id) => updateStudio({ blueVoice: id })}
              onVoicesChanged={reloadVoices}
            />
            <VoiceSettings
              busy={busy}
              language={language}
              languages={languages}
              speaker={speaker}
              targetSpeaker={targetSpeaker}
              setLanguage={(nextLanguage) => setStudio((current) => ({ ...current, language: nextLanguage, phonemes: keepTakeIpa(current) }))}
              setSpeaker={(nextSpeaker) => setStudio((current) => ({ ...current, speaker: nextSpeaker, phonemes: keepTakeIpa(current) }))}
              setTargetSpeaker={(nextSpeaker) => setStudio((current) => ({ ...current, targetSpeaker: nextSpeaker, phonemes: keepTakeIpa(current) }))}
            />
          </aside>
        </div>
      </div>
    </AppFrame>
  );
}
