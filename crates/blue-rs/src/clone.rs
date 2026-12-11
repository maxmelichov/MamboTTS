//! Voice cloning: a reference recording in, a BlueV3 voice style out.
//!
//! This is blue-onnx's BlueV3 path (`blue_onnx/style.py`,
//! `_release_style_from_wav`, BlueTTS main 3.1.0): the clip is mixed to
//! mono, resampled to 44.1 kHz with the resampler the model was trained with
//! ([`resample_training`]) and rounded to the 16-bit grid, refused under one
//! second, right-padded to whole latent frames (`tts.json`
//! `blue_release.reference.pad_to_multiple`, 3072) and read by the bundle's
//! `reference_encoder.onnx`, which returns `style_ttl` [1, 50, 256] and
//! `style_dp` [1, 8, 16] directly. The graph reads only about the first 9 s.
//!
//! `tests/clone_parity.rs` checks the styles against blue-onnx's on the same
//! clips.

use std::{io::Cursor, path::Path};

use anyhow::{Context, Result, anyhow, bail};
use ndarray::{Array2, Array3};
use ort::{session::Session, value::Tensor};
use serde_json::{Value, json};
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_NULL, DecoderOptions},
    errors::Error as SymphoniaError,
    formats::FormatOptions,
    io::{MediaSourceStream, MediaSourceStreamOptions},
    meta::MetadataOptions,
    probe::Hint,
};

use crate::{RELEASE_MODEL, VoiceStyle, load_session, output_array3};

/// The file name of the graph in a BlueV3 bundle.
pub const REFERENCE_ENCODER: &str = "reference_encoder.onnx";

/// The shortest clip the reference encoder is given (blue-onnx refuses
/// shorter ones too).
pub const MIN_REFERENCE_SECONDS: f64 = 1.0;

/// About how much of the clip the graph reads.
pub const READ_SECONDS: f64 = 9.0;

/// The reference settings of a bundle's `tts.json` (`blue_release.reference`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceSettings {
    pub sample_rate: u32,
    pub pad_to_multiple: usize,
}

impl Default for ReferenceSettings {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            pad_to_multiple: 3072,
        }
    }
}

impl ReferenceSettings {
    /// The settings `tts.json` states, the release's defaults where it is silent.
    pub fn from_tts_json(tts: &Value) -> Self {
        let reference = &tts["blue_release"]["reference"];
        let default = Self::default();
        Self {
            sample_rate: reference["sample_rate"]
                .as_u64()
                .map(|v| v as u32)
                .unwrap_or(default.sample_rate),
            pad_to_multiple: reference["pad_to_multiple"]
                .as_u64()
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(default.pad_to_multiple),
        }
    }
}

/// A decoded clip: mono samples (channels averaged) and their rate.
#[derive(Clone, Debug)]
pub struct Clip {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Clip {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate.max(1) as f64
    }
}

/// Decode an audio file's bytes (WAV, MP3, FLAC, Ogg Vorbis, M4A/AAC) to
/// mono float samples. Integer PCM reads as libsndfile reads it (`i16 /
/// 32768`), and the channels are averaged in float32 as numpy's
/// `wav.mean(axis=1)` averages them.
pub fn decode_audio(bytes: Vec<u8>, extension: Option<&str>) -> Result<Clip> {
    let mut hint = Hint::new();
    if let Some(extension) = extension {
        hint.with_extension(extension);
    }
    let source = MediaSourceStream::new(Box::new(Cursor::new(bytes)), MediaSourceStreamOptions::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            source,
            &FormatOptions {
                enable_gapless: true,
                ..FormatOptions::default()
            },
            &MetadataOptions::default(),
        )
        .map_err(|err| anyhow!("this file is not audio MamboTTS can read ({err}); use WAV, MP3, FLAC, OGG or M4A"))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|track| track.codec_params.codec != CODEC_TYPE_NULL)
        .context("the file has no audio track")?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|err| anyhow!("cannot decode this audio: {err}"))?;
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(0);
    let mut interleaved: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(err) => return Err(anyhow!("cannot read this audio: {err}")),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            // A damaged frame is skipped, as decoders do.
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(err) => return Err(anyhow!("cannot decode this audio: {err}")),
        };
        let spec = *decoded.spec();
        sample_rate = spec.rate;
        channels = spec.channels.count();
        let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buffer.copy_interleaved_ref(decoded);
        interleaved.extend_from_slice(buffer.samples());
    }
    if sample_rate == 0 || channels == 0 {
        bail!("the audio has no sample rate or channels");
    }
    let samples = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| {
                // numpy's float32 mean: the sum in order, then the division.
                let mut sum = 0.0f32;
                for &value in frame {
                    sum += value;
                }
                sum / channels as f32
            })
            .collect()
    };
    Ok(Clip {
        samples,
        sample_rate,
    })
}

/// Read and decode an audio file ([`decode_audio`]).
pub fn read_audio(path: impl AsRef<Path>) -> Result<Clip> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    decode_audio(bytes, path.extension().and_then(|e| e.to_str()))
}

/// The modified Bessel function of the first kind, order zero, by its power
/// series (converges for every argument the Kaiser window gives).
fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..500 {
        let factor = half / k as f64;
        term *= factor * factor;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The resampler the BlueV3 model was trained with: windowed-sinc
/// interpolation with a Kaiser window, torchaudio's `sinc_interp_kaiser`
/// (blue-onnx `_resample_training`: lowpass width 64, rolloff 0.9476, beta
/// 14.77). The kernels are computed in float64 and used in float32, as there.
pub fn resample_training(wav: &[f32], orig_sr: u32, new_sr: u32) -> Vec<f32> {
    const LOWPASS_FILTER_WIDTH: f64 = 64.0;
    const ROLLOFF: f64 = 0.9475937167399596;
    const BETA: f64 = 14.769656459379492;
    let g = gcd(orig_sr as u64, new_sr as u64);
    let (orig, new) = ((orig_sr as u64 / g) as usize, (new_sr as u64 / g) as usize);
    if orig == new {
        return wav.to_vec();
    }
    let base = orig.min(new) as f64 * ROLLOFF;
    let width = (LOWPASS_FILTER_WIDTH * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    let i0_beta = bessel_i0(BETA);
    // kernels[j][i]: output phase j, input tap i (idx = (i - width) / orig).
    let mut kernels = vec![0.0f32; new * taps];
    for j in 0..new {
        for i in 0..taps {
            let idx = (i as f64 - width as f64) / orig as f64;
            let mut t = (-(j as f64) / new as f64 + idx) * base;
            t = t.clamp(-LOWPASS_FILTER_WIDTH, LOWPASS_FILTER_WIDTH);
            let ratio = t / LOWPASS_FILTER_WIDTH;
            let window = bessel_i0(BETA * (1.0 - ratio * ratio).sqrt()) / i0_beta;
            let t = t * std::f64::consts::PI;
            let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
            kernels[j * taps + i] = (sinc * window * (base / orig as f64)) as f32;
        }
    }
    let mut x = vec![0.0f32; width + wav.len() + width + orig];
    x[width..width + wav.len()].copy_from_slice(wav);
    let frames = (x.len() - taps) / orig + 1;
    let wanted = (new as u128 * wav.len() as u128).div_ceil(orig as u128) as usize;
    let mut out = Vec::with_capacity(frames * new);
    'frames: for f in 0..frames {
        let window = &x[f * orig..f * orig + taps];
        for j in 0..new {
            if out.len() == wanted {
                break 'frames;
            }
            let kernel = &kernels[j * taps..(j + 1) * taps];
            // float32 products summed in float64: within rounding of the
            // reference's float32 matmul, and the 16-bit rounding after it
            // absorbs the difference.
            let mut acc = 0.0f64;
            for (a, b) in window.iter().zip(kernel) {
                acc += (*a * *b) as f64;
            }
            out.push(acc as f32);
        }
    }
    out.truncate(wanted);
    out
}

/// The waveform the graph reads: at the reference rate (resampled and
/// rounded to the 16-bit grid when it was not), at least a second long, and
/// right-padded with zeros to whole latent frames.
pub fn reference_input(clip: &Clip, settings: ReferenceSettings) -> Result<Vec<f32>> {
    let sr = settings.sample_rate;
    let mut wav = if clip.sample_rate != sr {
        // An upsampled clip has an empty band above its own Nyquist, and the
        // encoder reads log-spectra: rounding to the 16-bit grid gives that
        // band a defined floor whichever resampler produced it (blue-onnx).
        resample_training(&clip.samples, clip.sample_rate, sr)
            .into_iter()
            .map(|v| (v * 32767.0f32).round_ties_even() / 32767.0f32)
            .collect()
    } else {
        clip.samples.clone()
    };
    let seconds = wav.len() as f64 / sr as f64;
    if seconds < MIN_REFERENCE_SECONDS {
        bail!("the clip is {seconds:.2} s long: use at least 1 s of speech (8-10 s works best)");
    }
    let k = settings.pad_to_multiple;
    let pad = (k - wav.len() % k) % k;
    wav.resize(wav.len() + pad, 0.0);
    Ok(wav)
}

/// A bundle's `reference_encoder.onnx`, loaded once and reused.
pub struct ReferenceEncoder {
    session: Session,
    settings: ReferenceSettings,
    model: Option<String>,
}

impl ReferenceEncoder {
    /// The graph of the bundle in `dir`, with its `tts.json` settings and
    /// model label.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let path = dir.join(REFERENCE_ENCODER);
        if !path.is_file() {
            bail!("{} is missing: voice cloning needs the bundle's reference encoder", path.display());
        }
        let tts: Value = std::fs::read_to_string(dir.join("tts.json"))
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or(Value::Null);
        Ok(Self {
            session: load_session(&path)?,
            settings: ReferenceSettings::from_tts_json(&tts),
            model: tts["blue_release"]["model"].as_str().map(str::to_owned),
        })
    }

    pub fn settings(&self) -> ReferenceSettings {
        self.settings
    }

    /// The style of a decoded clip.
    pub fn style_from_clip(&mut self, clip: &Clip) -> Result<VoiceStyle> {
        let wav = reference_input(clip, self.settings)?;
        let len = wav.len();
        let input = Array2::from_shape_vec((1, len), wav)?;
        let outputs = self.session.run(ort::inputs! {
            "wav" => Tensor::from_array(input)?,
        })?;
        let ttl: Array3<f32> = output_array3(&outputs["style_ttl"])?;
        let dp: Array3<f32> = output_array3(&outputs["style_dp"])?;
        if !(ttl.iter().all(|v| v.is_finite()) && dp.iter().all(|v| v.is_finite())) {
            bail!("the reference encoder returned non-finite style tokens for this clip");
        }
        let mut style = VoiceStyle::new(ttl, dp);
        style.model = Some(self.model.clone().unwrap_or_else(|| RELEASE_MODEL.to_owned()));
        Ok(style)
    }

    /// The style of an audio file's bytes ([`decode_audio`]).
    pub fn style_from_bytes(&mut self, bytes: Vec<u8>, extension: Option<&str>) -> Result<VoiceStyle> {
        let clip = decode_audio(bytes, extension)?;
        self.style_from_clip(&clip)
    }
}

/// A voice JSON payload as blue-onnx's `export_voice_style` writes it
/// (`style_ttl` / `style_dp` as nested data with dims, the model label,
/// `metadata`), plus anything in `extra` (MamboTTS adds the voice's name).
pub fn voice_payload(style: &VoiceStyle, metadata: Value, extra: Value) -> Value {
    fn tensor(array: &Array3<f32>) -> Value {
        let (a, b, c) = array.dim();
        let data: Vec<Value> = (0..a)
            .map(|i| {
                Value::Array(
                    (0..b)
                        .map(|j| Value::Array((0..c).map(|k| json!(array[[i, j, k]] as f64)).collect()))
                        .collect(),
                )
            })
            .collect();
        json!({ "data": data, "dims": [a, b, c] })
    }
    let mut payload = json!({
        "style_ttl": tensor(&style.ttl),
        "style_dp": tensor(&style.dp),
        "metadata": metadata,
    });
    if let Some(model) = style.model() {
        payload["model"] = json!(model);
    }
    if let (Value::Object(target), Value::Object(extra)) = (&mut payload, extra) {
        target.extend(extra);
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i0_matches_known_values() {
        assert!((bessel_i0(0.0) - 1.0).abs() < 1e-15);
        assert!((bessel_i0(1.0) - 1.2660658777520082).abs() < 1e-14);
        // numpy.i0(14.769656459379492)
        assert!((bessel_i0(14.769656459379492) / 271903.64068146 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn same_rate_is_unchanged_and_lengths_follow_the_ratio() {
        let wav: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin()).collect();
        assert_eq!(resample_training(&wav, 44_100, 44_100), wav);
        assert_eq!(resample_training(&wav, 24_000, 44_100).len(), 1838); // ceil(1000 * 147 / 80)
        assert_eq!(resample_training(&wav, 48_000, 44_100).len(), 919); // ceil(1000 * 147 / 160)
    }

    #[test]
    fn short_clips_are_refused_and_long_ones_padded() {
        let short = Clip {
            samples: vec![0.0; 44_000],
            sample_rate: 44_100,
        };
        assert!(reference_input(&short, ReferenceSettings::default()).is_err());
        let clip = Clip {
            samples: vec![0.1; 44_100],
            sample_rate: 44_100,
        };
        let wav = reference_input(&clip, ReferenceSettings::default()).unwrap();
        assert_eq!(wav.len() % 3072, 0);
        assert_eq!(wav.len(), 46_080);
    }
}
