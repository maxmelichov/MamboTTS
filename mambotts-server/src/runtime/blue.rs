use std::{collections::HashMap, path::PathBuf, sync::OnceLock};

use anyhow::{Context, Result, bail};
use blue_rs::{
    BlueTts, SynthesisOptions, VoiceStyle,
    clone::ReferenceEncoder,
    phonemize::{Language, Phonemizer},
};

use super::{
    ChunkCallback, Language as RuntimeLanguage, Runtime, SpokenChunk, VoiceItem,
    custom_voices::{CustomVoices, clean_name},
};

use mambotts_registry::{BLUE_POLYG2P_DIR, BLUE_VOICES, DEFAULT_BLUE_VOICE, blue_voice_name};

pub struct BlueRuntime {
    tts: BlueTts,
    phonemizer: Phonemizer,
    styles: HashMap<String, VoiceStyle>,
    languages: Vec<RuntimeLanguage>,
    model_dir: PathBuf,
    /// Voices cloned from recordings.
    custom: CustomVoices,
    /// The bundle's `reference_encoder.onnx`, loaded on the first clone.
    encoder: Option<ReferenceEncoder>,
}

/// The `--lexicon` TSV, if the server was started with one.
static LEXICON_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Record the force lexicon every Hebrew G2P in this process should use.
///
/// Called once from the CLI before any model is loaded; a later call is
/// ignored, which keeps the flag a start-up decision.
pub fn set_lexicon_path(path: PathBuf) {
    let _ = LEXICON_PATH.set(path);
}

fn lexicon_path() -> Option<&'static PathBuf> {
    LEXICON_PATH.get()
}

impl BlueRuntime {
    pub fn load(
        model_dir: PathBuf,
        renikud_path: PathBuf,
        speaker: u8,
        target_speaker: u8,
        custom_voices_dir: Option<PathBuf>,
    ) -> Result<Self> {
        if !renikud_path.is_file() {
            bail!(
                "RenikudPlus ONNX model is missing at {}",
                renikud_path.display()
            );
        }
        let tts = BlueTts::from_dir(&model_dir)
            .with_context(|| format!("load Blue ONNX models from {}", model_dir.display()))?;
        // RenikudPlus runs natively in-process (ONNX). Do not shell out to uv/git —
        // that downloaded a second package copy and hung first Hebrew synth.
        // The front end is part of the model: polyg2p's lexicons sit in the
        // bundle, and a missing one fails here rather than at the first request.
        let polyg2p_dir = model_dir.join(BLUE_POLYG2P_DIR);
        let mut phonemizer =
            Phonemizer::open(Some(&renikud_path), Some(&polyg2p_dir), Language::English)
                .with_context(|| {
                    format!(
                        "load the text front end (RenikudPlus at {}, polyg2p data at {})",
                        renikud_path.display(),
                        polyg2p_dir.display()
                    )
                })?;
        phonemizer.set_speakers(speaker, target_speaker);
        // `--lexicon` is a property of the process rather than of one model, so
        // it survives the /v1/load the desktop sends after startup.
        if let Some(path) = lexicon_path() {
            phonemizer
                .set_hebrew_lexicon(path, "")
                .with_context(|| format!("load force lexicon from {}", path.display()))?;
        }

        // The release's graphs and voices are checkpoint bluev3-702000
        // (BlueV3 v3.0.1). An earlier release's bundle still runs, with its
        // own voices, while the app upgrades it in the background.
        match tts.model() {
            Some(blue_rs::RELEASE_MODEL) => {}
            Some(model) if blue_rs::PREVIOUS_MODELS.contains(&model) => eprintln!(
                "BlueV3 bundle {} is an earlier release ({model}); the current one is {}",
                model_dir.display(),
                blue_rs::RELEASE_MODEL
            ),
            other => bail!(
                "{} is not a BlueV3 v3.0.1 bundle: its tts.json names model {other:?}, expected {:?}",
                model_dir.display(),
                blue_rs::RELEASE_MODEL
            ),
        }
        let voices_dir = model_dir.join("voices");
        let mut styles = HashMap::new();
        for voice in BLUE_VOICES {
            let path = voices_dir.join(voice.file);
            let style = VoiceStyle::from_json(&path)
                .with_context(|| format!("load Blue voice style {}", path.display()))?;
            tts.check_voice(&style)
                .with_context(|| format!("Blue voice style {}", path.display()))?;
            styles.insert(voice.name.to_owned(), style);
        }
        let custom = CustomVoices::open(custom_voices_dir, |style| tts.check_voice(style))?;
        Ok(Self {
            tts,
            phonemizer,
            styles,
            model_dir,
            custom,
            encoder: None,
            languages: vec![
                language("en", 0),
                language("he", 1),
                language("es", 2),
                language("de", 3),
                language("it", 4),
                language("ru", 5),
            ],
        })
    }

    fn language_for(text: &str, requested: &str) -> Result<(Language, &'static str)> {
        let requested = requested.trim().to_ascii_lowercase();
        let code = if requested.is_empty() || requested == "auto" {
            let has = |range: std::ops::RangeInclusive<char>| {
                text.chars().any(|character| range.contains(&character))
            };
            if has('\u{0590}'..='\u{05ff}') {
                "he"
            } else if has('\u{0400}'..='\u{04ff}') {
                "ru"
            } else {
                "en"
            }
        } else {
            requested.as_str()
        };
        let language = match code {
            "en" | "en-us" => Language::English,
            "he" => Language::Hebrew,
            "es" => Language::Spanish,
            "de" | "ge" => Language::German,
            "it" => Language::Italian,
            "ru" | "ru-ru" => Language::Russian,
            _ => bail!("unsupported Blue language `{code}`; expected he, en, es, de, it, or ru"),
        };
        Ok((language, language.code()))
    }

    /// The language of a phoneme request.
    ///
    /// IPA has no script to detect, so with `auto` the leading `<xx>` routing
    /// tag the G2P writes (and the Python bindings keep) decides, then the
    /// script check of [`Self::language_for`], then English.
    fn phoneme_language_for(phonemes: &str, requested: &str) -> Result<(Language, &'static str)> {
        let requested = requested.trim();
        if requested.is_empty() || requested.eq_ignore_ascii_case("auto") {
            let tagged = phonemes
                .trim_start()
                .strip_prefix('<')
                .and_then(|rest| rest.split_once('>'))
                .map(|(code, _)| code.trim().to_ascii_lowercase())
                .filter(|code| SUPPORTED_CODES.contains(&code.as_str()));
            if let Some(code) = tagged {
                return Self::language_for(phonemes, &code);
            }
        }
        Self::language_for(phonemes, requested)
    }

    /// The style of a request's voice: a bundle voice by name in any letter
    /// case, else a cloned voice by id or name; none means the default.
    fn style(&self, voice: Option<&str>) -> Result<&VoiceStyle> {
        let requested = voice.map(str::trim).filter(|v| !v.is_empty()).unwrap_or(DEFAULT_BLUE_VOICE);
        if let Some(style) = self.styles.get(blue_voice_name(requested)) {
            return Ok(style);
        }
        if let Some(voice) = self.custom.find(requested) {
            return Ok(&voice.style);
        }
        bail!(
            "unknown Blue voice `{requested}`; this bundle has {}",
            self.voice_items()
                .iter()
                .map(|voice| voice.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

impl Runtime for BlueRuntime {
    fn languages(&self) -> &[RuntimeLanguage] {
        &self.languages
    }

    fn voice_items(&self) -> Vec<VoiceItem> {
        BLUE_VOICES
            .iter()
            .map(|voice| VoiceItem {
                id: voice.name.to_owned(),
                name: voice.name.to_owned(),
                custom: false,
            })
            .chain(self.custom.iter().map(|voice| voice.item()))
            .collect()
    }

    fn set_custom_voices_dir(&mut self, dir: Option<PathBuf>) -> Result<()> {
        if self.custom.dir() == dir.as_deref() {
            return Ok(());
        }
        let tts = &self.tts;
        self.custom = CustomVoices::open(dir, |style| tts.check_voice(style))?;
        Ok(())
    }

    fn clone_voice(&mut self, name: &str, audio: Vec<u8>, extension: Option<&str>) -> Result<VoiceItem> {
        clean_name(name)?;
        if self.encoder.is_none() {
            self.encoder = Some(ReferenceEncoder::from_dir(&self.model_dir)?);
        }
        let encoder = self.encoder.as_mut().expect("loaded above");
        let clip = blue_rs::clone::decode_audio(audio, extension)?;
        let seconds = clip.seconds();
        let style = encoder.style_from_clip(&clip)?;
        self.tts.check_voice(&style)?;
        self.custom.add(
            name,
            style,
            serde_json::json!({
                "seconds": (seconds * 100.0).round() / 100.0,
                "sample_rate": clip.sample_rate,
                "read_seconds": seconds.min(blue_rs::clone::READ_SECONDS),
            }),
        )
    }

    fn rename_voice(&mut self, id: &str, name: &str) -> Result<VoiceItem> {
        self.custom.rename(id, name)
    }

    fn delete_voice(&mut self, id: &str) -> Result<()> {
        self.custom.delete(id)
    }

    fn sample_rate(&self) -> u32 {
        self.tts.sample_rate()
    }

    /// The chunks a synthesis of `text` speaks, cut by the same streamed
    /// front end ([`blue_rs::stream_text_chunks`]): for a Hebrew text over
    /// one G2P window, the whole-text G2P this used to run read some words
    /// differently from what was then spoken.
    fn phonemize_chunks(&mut self, text: &str, language: &str) -> Result<Vec<String>> {
        let (_, code) = Self::language_for(text, language)?;
        let max_ids = self.tts.max_chunk_tokens();
        let mut chunks = Vec::new();
        blue_rs::stream_text_chunks(&mut self.phonemizer, text, code, max_ids, |chunk| {
            chunks.push(strip_language_tags(chunk));
            Ok(())
        })?;
        Ok(chunks)
    }

    /// Niqqud for the text as it is spoken: the release's text preparation
    /// first (numbers, times, dates, units and the bot rules, as synthesis
    /// runs it), then RenikudPlus. Vocalizing the raw text skipped that, so
    /// the niqqud (and the IPA read from it) left out what the preparation
    /// adds: `ב-14:30` came back as "בשתיים וחצי", while the audio says
    /// "בשתיים וחצי אחר הצהריים".
    fn diacritize(&mut self, text: &str, stress: bool) -> Result<String> {
        let prepared = self.phonemizer.prepare(text, Language::Hebrew);
        self.phonemizer.diacritize(&prepared, stress)
    }

    fn set_speakers(&mut self, speaker: u8, target_speaker: u8) {
        self.phonemizer.set_speakers(speaker, target_speaker);
    }

    fn supported_phonemes(&self) -> Vec<char> {
        self.tts.supported_phonemes()
    }

    fn synthesize_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        language: &str,
        speed: f64,
        steps: u32,
        on_chunk: &mut ChunkCallback<'_>,
    ) -> Result<Vec<f32>> {
        let (_, language_code) = Self::language_for(text, language)?;
        let style = self.style(voice)?.clone();
        let sample_rate = self.tts.sample_rate();
        self.tts.synthesize_text_streaming_with_info(
            &mut self.phonemizer,
            text,
            &style,
            SynthesisOptions {
                lang: language_code.to_owned(),
                speed: effective_speed(speed, language_code),
                total_step: effective_steps(steps),
                ..SynthesisOptions::default()
            },
            |chunk, info| on_chunk(chunk, sample_rate, &spoken(chunk, info, language_code)),
        )
    }

    fn synthesize_phonemes_streaming(
        &mut self,
        phonemes: &str,
        voice: Option<&str>,
        language: &str,
        speed: f64,
        steps: u32,
        on_chunk: &mut ChunkCallback<'_>,
    ) -> Result<Vec<f32>> {
        let (_, language_code) = Self::phoneme_language_for(phonemes, language)?;
        let style = self.style(voice)?.clone();
        let sample_rate = self.tts.sample_rate();
        // Streamed chunk by chunk like the text path, so the client hears the
        // start early, every frame stays small, and a cancel from the callback
        // stops the run at the next chunk instead of after the whole text.
        self.tts.create_streaming_with_info(
            phonemes,
            &style,
            SynthesisOptions {
                lang: language_code.to_owned(),
                speed: effective_speed(speed, language_code),
                total_step: effective_steps(steps),
                ..SynthesisOptions::default()
            },
            |chunk, info| on_chunk(chunk, sample_rate, &spoken(chunk, info, language_code)),
        )
    }
}

/// What the callback is told about a chunk.
fn spoken(samples: &[f32], info: &blue_rs::ChunkInfo, language: &str) -> SpokenChunk {
    SpokenChunk {
        phonemes: strip_language_tags(info.phonemes.clone()),
        language: language.to_owned(),
        duration: info.duration,
        samples: samples.len(),
    }
}

/// The speed the engine runs at, as bluetts.com sets it.
///
/// A request's speed is the engine's speed, exactly as the site's slider
/// sends it. Unset (zero) means the release's default, 1.0, in every
/// language (BlueV3 v3.0.1: the voice's `speed_scale[lang]` multiplies the
/// speed, so 1.0 is each voice's natural pace; v3.0.0's 0.9 Hebrew / 0.95
/// others are gone).
fn effective_speed(requested: f64, _language_code: &str) -> f64 {
    if requested > 0.0 {
        requested
    } else {
        blue_rs::DEFAULT_SPEED
    }
}

/// bluetts.com's Quality slider: its step count, 5 to 16, 8 by default.
pub const DEFAULT_STEPS: u32 = 8;

/// The step count the engine runs: the request's, or the site's default 8
/// when the request left it unset (zero).
fn effective_steps(requested: u32) -> usize {
    let steps = if requested == 0 {
        DEFAULT_STEPS
    } else {
        requested
    };
    steps as usize
}

fn language(name: &str, id: i32) -> RuntimeLanguage {
    RuntimeLanguage {
        name: name.to_owned(),
        id,
    }
}

/// The language codes the release speaks, as its routing tags spell them.
const SUPPORTED_CODES: [&str; 6] = ["en", "es", "de", "it", "ru", "he"];

fn strip_language_tags(phonemes: String) -> String {
    SUPPORTED_CODES
        .into_iter()
        .fold(phonemes, |output, language| {
            output
                .replace(&format!("<{language}>"), "")
                .replace(&format!("</{language}>"), "")
        })
}

#[cfg(test)]
mod site_parity;

#[cfg(test)]
mod tests {
    use super::{BlueRuntime, effective_steps, strip_language_tags};

    #[test]
    fn unset_steps_are_the_sites_default_eight() {
        assert_eq!(effective_steps(0), 8);
        assert_eq!(effective_steps(5), 5);
        assert_eq!(effective_steps(16), 16);
    }

    #[test]
    fn detects_hebrew_and_rejects_unsupported_languages() {
        assert_eq!(BlueRuntime::language_for("שלום", "auto").unwrap().1, "he");
        assert_eq!(BlueRuntime::language_for("Hello", "auto").unwrap().1, "en");
        assert_eq!(BlueRuntime::language_for("Hola", "es").unwrap().1, "es");
        assert_eq!(BlueRuntime::language_for("Hallo", "de").unwrap().1, "de");
        assert_eq!(BlueRuntime::language_for("Ciao", "it").unwrap().1, "it");
        assert_eq!(BlueRuntime::language_for("Привет", "auto").unwrap().1, "ru");
        assert_eq!(BlueRuntime::language_for("Привет", "ru").unwrap().1, "ru");
        assert!(BlueRuntime::language_for("Bonjour", "fr").is_err());
    }

    #[test]
    fn auto_phoneme_input_takes_its_language_from_the_leading_tag() {
        let code = |phonemes: &str, requested: &str| {
            BlueRuntime::phoneme_language_for(phonemes, requested)
                .unwrap()
                .1
        };
        assert_eq!(code("<he>ʃalˈom</he>", "auto"), "he");
        assert_eq!(code("  <ru>prʲɪvʲˈet</ru>", ""), "ru");
        assert_eq!(code("<it>ʧˈao</it>", "AUTO"), "it");
        // An explicit language wins over the tag.
        assert_eq!(code("<he>ʃalˈom</he>", "en"), "en");
        // No tag, or one the release does not speak: script detection, then English.
        assert_eq!(code("ʃalˈom", "auto"), "en");
        assert_eq!(code("<fr>bɔ̃ʒˈuʁ</fr>", "auto"), "en");
        assert!(BlueRuntime::phoneme_language_for("ʃalˈom", "fr").is_err());
    }

    #[test]
    fn strips_internal_language_tags_from_preview_ipa() {
        assert_eq!(
            strip_language_tags("<he>ʃalˈom</he> , <en>həlˈoʊ</en>".into()),
            "ʃalˈom , həlˈoʊ"
        );
    }
}
