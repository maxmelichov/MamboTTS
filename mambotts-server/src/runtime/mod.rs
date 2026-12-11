use std::path::PathBuf;

use anyhow::Result;
use serde::Serialize;
use utoipa::ToSchema;

mod blue;

pub use blue::{BlueRuntime, set_lexicon_path};

mod custom_voices;

/// The `--voices-dir` the server was started with, if any.
static DEFAULT_VOICES_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Record where cloned voices go when a load names no directory. Called
/// once from the CLI; a later call is ignored.
pub fn set_default_voices_dir(dir: PathBuf) {
    let _ = DEFAULT_VOICES_DIR.set(dir);
}

pub fn default_voices_dir() -> Option<&'static PathBuf> {
    DEFAULT_VOICES_DIR.get()
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct Language {
    pub name: String,
    pub id: i32,
}

/// A voice the loaded model can speak: one of the bundle's, or one cloned
/// from a recording (`custom`), which can be renamed and deleted.
#[derive(Debug, Clone, Serialize, ToSchema, PartialEq)]
pub struct VoiceItem {
    /// What a speech request's `voice` names.
    pub id: String,
    /// What a person sees.
    pub name: String,
    pub custom: bool,
}

/// What one spoken chunk was, handed to the synthesis callback with its
/// samples: the phonemes the graphs read, the language they were tagged
/// with, and how long it is.
#[derive(Debug, Clone, Serialize)]
pub struct SpokenChunk {
    pub phonemes: String,
    pub language: String,
    /// Seconds the model was asked to speak (after the speed).
    pub duration: f32,
    /// Samples the callback got for this chunk, the join silence before it included.
    pub samples: usize,
}

/// The synthesis callback: a chunk's samples, the sample rate, and what it was.
pub type ChunkCallback<'a> = dyn FnMut(&[f32], u32, &SpokenChunk) -> Result<()> + 'a;

pub trait Runtime: Send {
    fn languages(&self) -> &[Language];
    /// The ids of every voice (the bundle's, then the cloned ones).
    fn voices(&self) -> Option<Vec<String>> {
        Some(self.voice_items().into_iter().map(|voice| voice.id).collect())
    }
    fn voice_items(&self) -> Vec<VoiceItem>;
    /// Where cloned voices are kept (`None`: in memory only). A different
    /// directory reloads them from there.
    fn set_custom_voices_dir(&mut self, dir: Option<PathBuf>) -> Result<()>;
    /// Make a voice from a recording's bytes (`extension` hints the format).
    fn clone_voice(&mut self, name: &str, audio: Vec<u8>, extension: Option<&str>) -> Result<VoiceItem>;
    fn rename_voice(&mut self, id: &str, name: &str) -> Result<VoiceItem>;
    fn delete_voice(&mut self, id: &str) -> Result<()>;
    fn sample_rate(&self) -> u32;
    /// The phonemes `text` is spoken as, one entry per chunk, exactly as a
    /// synthesis of it cuts and feeds them.
    fn phonemize_chunks(&mut self, text: &str, language: &str) -> Result<Vec<String>>;
    fn diacritize(&mut self, text: &str, stress: bool) -> Result<String>;
    /// Change the RenikudPlus speaker hints without reloading anything.
    fn set_speakers(&mut self, speaker: u8, target_speaker: u8);
    fn supported_phonemes(&self) -> Vec<char>;
    /// `speed` zero is the default speed (1.0); `steps` zero is the
    /// default step count (bluetts.com's Quality slider at 8).
    fn synthesize_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        language: &str,
        speed: f64,
        steps: u32,
        on_chunk: &mut ChunkCallback<'_>,
    ) -> Result<Vec<f32>>;
    fn synthesize_phonemes_streaming(
        &mut self,
        phonemes: &str,
        voice: Option<&str>,
        language: &str,
        speed: f64,
        steps: u32,
        on_chunk: &mut ChunkCallback<'_>,
    ) -> Result<Vec<f32>>;
}

pub enum RuntimeParams {
    Blue {
        model_dir: PathBuf,
        renikud_path: PathBuf,
        speaker: u8,
        target_speaker: u8,
        /// Where cloned voices are kept; `None` keeps them in memory only.
        voices_dir: Option<PathBuf>,
    },
}

/// The code a request's `language` names: `English`, `en-US` and `en` are
/// all `en`, and an empty value is `auto`.
pub fn language_code_alias(language: &str) -> String {
    match language.trim().to_lowercase().as_str() {
        "" | "auto" => "auto".into(),
        "english" | "american english" | "american" | "british english" | "british" | "en-us"
        | "en-gb" => "en".into(),
        "hebrew" => "he".into(),
        "spanish" => "es".into(),
        "german" | "ge" => "de".into(),
        "italian" => "it".into(),
        "russian" | "ru-ru" => "ru".into(),
        other => other.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::language_code_alias;

    #[test]
    fn language_names_and_regional_codes_resolve_to_the_bare_code() {
        assert_eq!(language_code_alias("English"), "en");
        assert_eq!(language_code_alias(" en-US "), "en");
        assert_eq!(language_code_alias("Hebrew"), "he");
        assert_eq!(language_code_alias("RU"), "ru");
        assert_eq!(language_code_alias("ru-RU"), "ru");
        assert_eq!(language_code_alias("ge"), "de");
        assert_eq!(language_code_alias(""), "auto");
        assert_eq!(language_code_alias("fr"), "fr");
    }
}
