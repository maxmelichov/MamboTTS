//! Voices cloned from recordings, kept as voice JSON files.
//!
//! Each voice is `<dir>/<id>.json`: the payload blue-onnx's
//! `export_voice_style` writes (`style_ttl`, `style_dp`, `model`,
//! `metadata`), so the file loads anywhere a BlueV3 voice does, plus the
//! name a person gave it (`name`) and when it was made (`created`, Unix
//! seconds). Without a directory the voices live in memory until the server
//! stops.

use std::{
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use blue_rs::VoiceStyle;
use serde_json::Value;

use super::VoiceItem;

/// The longest name a voice can have, in characters.
pub const MAX_NAME_CHARS: usize = 40;

/// Prefix of every cloned voice's id, so it can never shadow a bundle voice.
pub const ID_PREFIX: &str = "clone-";

pub struct CustomVoice {
    pub id: String,
    pub name: String,
    pub created: u64,
    pub style: VoiceStyle,
    /// The JSON as stored, rewritten with a new name on rename.
    payload: Value,
}

impl CustomVoice {
    pub fn item(&self) -> VoiceItem {
        VoiceItem {
            id: self.id.clone(),
            name: self.name.clone(),
            custom: true,
        }
    }
}

#[derive(Default)]
pub struct CustomVoices {
    dir: Option<PathBuf>,
    voices: Vec<CustomVoice>,
}

/// A name trimmed and checked: not empty, at most [`MAX_NAME_CHARS`].
pub fn clean_name(name: &str) -> Result<String> {
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() {
        bail!("give the voice a name");
    }
    if name.chars().count() > MAX_NAME_CHARS {
        bail!("a voice name can be at most {MAX_NAME_CHARS} characters");
    }
    Ok(name)
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

fn new_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    // A counter too, so two ids made within the clock's resolution differ.
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mixed = (nanos as u64 ^ count.rotate_left(40)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    format!("{ID_PREFIX}{:08x}", (mixed >> 32) as u32)
}

impl CustomVoices {
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The voices in `dir` (created if missing), oldest first. A file that
    /// is not a voice of this model is reported and skipped, never deleted.
    pub fn open(dir: Option<PathBuf>, check: impl Fn(&VoiceStyle) -> Result<()>) -> Result<Self> {
        let mut voices = Vec::new();
        if let Some(dir) = &dir {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
            for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
                let path = entry?.path();
                let Some(id) = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .and_then(|n| n.strip_suffix(".json"))
                    .filter(|id| id.starts_with(ID_PREFIX))
                    .map(str::to_owned)
                else {
                    continue;
                };
                match Self::read(&path, id, &check) {
                    Ok(voice) => voices.push(voice),
                    Err(err) => eprintln!("skipped cloned voice {}: {err:#}", path.display()),
                }
            }
        }
        voices.sort_by(|a, b| a.created.cmp(&b.created).then_with(|| a.id.cmp(&b.id)));
        Ok(Self { dir, voices })
    }

    fn read(path: &Path, id: String, check: impl Fn(&VoiceStyle) -> Result<()>) -> Result<CustomVoice> {
        let raw = std::fs::read_to_string(path)?;
        let payload: Value = serde_json::from_str(&raw)?;
        let style = VoiceStyle::from_json_str(&raw)?;
        check(&style)?;
        Ok(CustomVoice {
            name: payload["name"].as_str().unwrap_or(&id).to_owned(),
            created: payload["created"].as_u64().unwrap_or_default(),
            id,
            style,
            payload,
        })
    }

    pub fn iter(&self) -> impl Iterator<Item = &CustomVoice> {
        self.voices.iter()
    }

    /// The voice with this id, or else with this name (any letter case).
    pub fn find(&self, voice: &str) -> Option<&CustomVoice> {
        let voice = voice.trim();
        self.voices
            .iter()
            .find(|v| v.id == voice)
            .or_else(|| self.voices.iter().find(|v| v.name.eq_ignore_ascii_case(voice)))
    }

    fn write(&self, voice: &CustomVoice) -> Result<()> {
        let Some(dir) = &self.dir else {
            return Ok(());
        };
        let path = dir.join(format!("{}.json", voice.id));
        let partial = dir.join(format!("{}.json.part", voice.id));
        std::fs::write(&partial, serde_json::to_vec(&voice.payload)?)
            .with_context(|| format!("write {}", partial.display()))?;
        std::fs::rename(&partial, &path).with_context(|| format!("save {}", path.display()))?;
        Ok(())
    }

    /// Keep a new voice made from `style`; `metadata` describes its recording.
    pub fn add(&mut self, name: &str, style: VoiceStyle, metadata: Value) -> Result<VoiceItem> {
        let name = clean_name(name)?;
        let id = loop {
            let id = new_id();
            if self.voices.iter().all(|v| v.id != id) {
                break id;
            }
        };
        let created = now();
        let payload = blue_rs::clone::voice_payload(
            &style,
            metadata,
            serde_json::json!({ "name": name, "created": created, "source": "MamboTTS voice cloning" }),
        );
        let voice = CustomVoice {
            id,
            name,
            created,
            style,
            payload,
        };
        self.write(&voice)?;
        let item = voice.item();
        self.voices.push(voice);
        Ok(item)
    }

    pub fn rename(&mut self, id: &str, name: &str) -> Result<VoiceItem> {
        let name = clean_name(name)?;
        let index = self
            .voices
            .iter()
            .position(|v| v.id == id)
            .with_context(|| format!("no cloned voice `{id}`"))?;
        let mut voice = std::mem::replace(
            &mut self.voices[index].payload,
            Value::Null,
        );
        voice["name"] = Value::String(name.clone());
        self.voices[index].payload = voice;
        self.voices[index].name = name;
        self.write(&self.voices[index])?;
        Ok(self.voices[index].item())
    }

    pub fn delete(&mut self, id: &str) -> Result<()> {
        let index = self
            .voices
            .iter()
            .position(|v| v.id == id)
            .with_context(|| format!("no cloned voice `{id}`"))?;
        if let Some(dir) = &self.dir {
            let path = dir.join(format!("{id}.json"));
            if path.exists() {
                std::fs::remove_file(&path).with_context(|| format!("delete {}", path.display()))?;
            }
        }
        self.voices.remove(index);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    fn style() -> VoiceStyle {
        VoiceStyle::from_json_str(
            &blue_rs::clone::voice_payload(
                &VoiceStyle::new(Array3::from_elem((1, 50, 256), 0.25), Array3::from_elem((1, 8, 16), -0.5)),
                serde_json::json!({}),
                serde_json::json!({ "model": blue_rs::RELEASE_MODEL }),
            )
            .to_string(),
        )
        .unwrap()
    }

    #[test]
    fn names_are_trimmed_and_bounded() {
        assert_eq!(clean_name("  My   voice ").unwrap(), "My voice");
        assert!(clean_name("   ").is_err());
        assert!(clean_name(&"x".repeat(41)).is_err());
    }

    #[test]
    fn voices_persist_rename_and_delete() {
        let dir = std::env::temp_dir().join(format!("mambotts-voices-test-{}", new_id()));
        let mut voices = CustomVoices::open(Some(dir.clone()), |_| Ok(())).unwrap();
        let item = voices.add("Grandma", style(), serde_json::json!({ "seconds": 9.5 })).unwrap();
        assert!(item.id.starts_with(ID_PREFIX) && item.custom);
        assert!(voices.find("grandma").is_some());

        let reopened = CustomVoices::open(Some(dir.clone()), |_| Ok(())).unwrap();
        let voice = reopened.find(&item.id).unwrap();
        assert_eq!(voice.name, "Grandma");
        assert_eq!(voice.style.model(), Some(blue_rs::RELEASE_MODEL));

        voices.rename(&item.id, "Savta").unwrap();
        let reopened = CustomVoices::open(Some(dir.clone()), |_| Ok(())).unwrap();
        assert_eq!(reopened.find(&item.id).unwrap().name, "Savta");

        voices.delete(&item.id).unwrap();
        assert!(voices.find(&item.id).is_none());
        let reopened = CustomVoices::open(Some(dir.clone()), |_| Ok(())).unwrap();
        assert_eq!(reopened.iter().count(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_voice_of_another_model_is_skipped() {
        let dir = std::env::temp_dir().join(format!("mambotts-voices-test-{}", new_id()));
        let mut voices = CustomVoices::open(Some(dir.clone()), |_| Ok(())).unwrap();
        voices.add("Old", style(), serde_json::json!({})).unwrap();
        let reopened = CustomVoices::open(Some(dir.clone()), |_| bail!("wrong model")).unwrap();
        assert_eq!(reopened.iter().count(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
