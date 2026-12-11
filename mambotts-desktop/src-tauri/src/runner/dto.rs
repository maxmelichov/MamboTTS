use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct ReadySignal {
    pub status: String,
    pub port: u16,
}

#[derive(Debug, Deserialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[derive(Debug, Deserialize)]
pub struct ErrorBody {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Serialize)]
pub struct RunnerInfo {
    pub base_url: String,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct LanguagesResponse {
    pub languages: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct VoicesResponse {
    pub voices: Vec<String>,
    /// The voices with their names; servers before voice cloning leave it out.
    #[serde(default)]
    pub items: Vec<VoiceItem>,
}

/// A voice the server can speak: one of the bundle's, or one cloned from a
/// recording (`custom`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceItem {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub custom: bool,
}

/// A voice to make from a recording: a file on disk (`path`), or the bytes
/// the webview recorded (`audio`, a WAV).
#[derive(Debug, Deserialize)]
pub struct CloneVoiceRequest {
    pub name: String,
    pub path: Option<String>,
    pub audio: Option<Vec<u8>>,
    /// The recording's file name, as a hint to its format.
    pub filename: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct LoadModelRequest {
    #[serde(default = "default_runtime")]
    pub runtime: String,
    pub model_path: String,
    pub renikud_path: String,
    pub speaker: Option<u8>,
    pub target_speaker: Option<u8>,
}

fn default_runtime() -> String {
    mambotts_registry::DEFAULT_RUNTIME_ID.into()
}

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    pub input: String,
    pub voice: Option<String>,
    pub output_path: Option<String>,
    pub language: Option<String>,
    pub input_is_phonemes: Option<bool>,
    pub speed: Option<f64>,
    /// The Quality slider's flow-matching steps (bluetts.com's 5 to 16).
    /// Unset is the server's default, 8.
    pub steps: Option<u32>,
    /// Also return the niqqud of the (Hebrew) input with the take.
    pub niqqud: Option<bool>,
    /// Chosen by the webview so it can cancel this synthesis by name.
    pub synthesis_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SpeechResult {
    /// The finished recording.
    pub path: String,
    /// How many chunks went over the channel, so the webview can wait for
    /// the last of them before it treats playback as complete.
    pub chunks: usize,
}

#[derive(Debug, Deserialize)]
pub struct PhonemizeRequest {
    pub input: String,
    pub language: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct PhonemizeResponse {
    pub phonemes: String,
}

/// The pointed text from `/v1/diacritize`. Older servers named the field
/// `phonemes` (it shared the phonemize response); newer ones call it `text`.
/// Either is accepted, so the app works against both.
#[derive(Debug, Deserialize)]
pub struct DiacritizeResponse {
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub phonemes: Option<String>,
}

impl DiacritizeResponse {
    pub fn into_text(self) -> Option<String> {
        self.text.or(self.phonemes)
    }
}

#[derive(Debug, Deserialize)]
pub struct PhonemeInventoryResponse {
    pub phonemes: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::DiacritizeResponse;

    fn read(body: serde_json::Value) -> Option<String> {
        serde_json::from_value::<DiacritizeResponse>(body)
            .unwrap()
            .into_text()
    }

    #[test]
    fn diacritize_text_is_read_under_either_name() {
        assert_eq!(
            read(serde_json::json!({"text": "שָׁלוֹם"})).as_deref(),
            Some("שָׁלוֹם")
        );
        assert_eq!(
            read(serde_json::json!({"phonemes": "שָׁלוֹם"})).as_deref(),
            Some("שָׁלוֹם")
        );
        assert_eq!(read(serde_json::json!({})), None);
    }
}
