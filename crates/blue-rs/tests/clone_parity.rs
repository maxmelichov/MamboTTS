//! Voice cloning against blue-onnx (BlueTTS main, `blue_onnx.style.export_voice_style`).
//!
//! `BLUEV3_CLONE_FIXTURES` names a directory of reference clips (`<stem>.wav`,
//! `.mp3`, `.flac`) each next to `<stem>.py.json`, the voice blue-onnx made
//! from it; `plans/voice-cloning/voice_cloning_001.py` writes them. The
//! bundle (`reference_encoder.onnx` and `tts.json`) comes from
//! `MAMBOTTS_BLUE_MODEL_DIR` or `BLUEV3_CLONE_MODEL_DIR`. Without both the
//! test is skipped.
//!
//! ```bash
//! BLUEV3_CLONE_FIXTURES=<dir> MAMBOTTS_BLUE_MODEL_DIR=<bundle> \
//!   cargo test -p blue-rs --release --test clone_parity -- --nocapture
//! ```

use std::path::PathBuf;

use blue_rs::{
    VoiceStyle,
    clone::{ReferenceEncoder, read_audio},
};

fn flat(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(flat).collect(),
        serde_json::Value::Number(n) => vec![n.as_f64().unwrap()],
        _ => Vec::new(),
    }
}

fn compare(name: &str, ours: &[f64], theirs: &[f64]) -> (f64, f64) {
    assert_eq!(ours.len(), theirs.len(), "{name}: length");
    let max_abs = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let dot: f64 = ours.iter().zip(theirs).map(|(a, b)| a * b).sum();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    (max_abs, dot / (norm(ours) * norm(theirs)))
}

#[test]
fn cloned_styles_match_blue_onnx() {
    let Ok(fixtures) = std::env::var("BLUEV3_CLONE_FIXTURES") else {
        eprintln!("BLUEV3_CLONE_FIXTURES is not set; skipped");
        return;
    };
    let Some(model_dir) = ["BLUEV3_CLONE_MODEL_DIR", "MAMBOTTS_BLUE_MODEL_DIR"]
        .iter()
        .find_map(|name| std::env::var(name).ok())
        .map(PathBuf::from)
    else {
        eprintln!("no bundle (BLUEV3_CLONE_MODEL_DIR / MAMBOTTS_BLUE_MODEL_DIR); skipped");
        return;
    };
    let mut encoder = ReferenceEncoder::from_dir(&model_dir).expect("reference encoder");
    let mut checked = 0;
    let mut entries: Vec<_> = std::fs::read_dir(&fixtures).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for reference in entries {
        let Some(stem) = reference
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".py.json"))
        else {
            continue;
        };
        let Some(clip_path) = ["wav", "mp3", "flac"]
            .iter()
            .map(|ext| reference.with_file_name(format!("{stem}.{ext}")))
            .find(|p| p.is_file())
        else {
            continue;
        };
        let expected: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&reference).unwrap()).unwrap();
        let clip = read_audio(&clip_path).unwrap();
        let style = encoder.style_from_clip(&clip).unwrap();
        let payload = blue_rs::clone::voice_payload(&style, serde_json::json!({}), serde_json::json!({}));
        // What we write must load back as a voice.
        VoiceStyle::from_json_str(&payload.to_string()).unwrap();
        assert_eq!(payload["model"], expected["model"], "{stem}: model label");
        let lossy = clip_path.extension().is_some_and(|e| e == "mp3");
        for key in ["style_ttl", "style_dp"] {
            assert_eq!(payload[key]["dims"], expected[key]["dims"], "{stem} {key} dims");
            let (max_abs, cosine) = compare(key, &flat(&payload[key]["data"]), &flat(&expected[key]["data"]));
            println!(
                "{stem:<22} {:>6.2} s @ {:>5} Hz  {key:<9}  max|diff| {max_abs:.3e}  cosine {cosine:.9}",
                clip.seconds(),
                clip.sample_rate
            );
            if lossy || clip.sample_rate != 44_100 {
                // Two MP3 decoders (mpg123 in libsndfile, symphonia here)
                // agree only to the codec's rounding. A resampled clip is
                // rounded to the 16-bit grid, and the float32 sums before
                // it (numpy's BLAS there) put a few dozen samples on the
                // other side of a rounding step; the encoder reads
                // log-spectra, so those few LSBs in near-silence move the
                // style by about this much (blue-onnx: two different
                // resamplers give ~0.985). That float32 matmul is BLAS's, so
                // its summation order is the machine's: fixtures made on
                // Windows (numpy's OpenBLAS) put 193-196 of 464k samples of
                // 48, 24 and 16 kHz clips a step away from ours, every one
                // within 0.005 of a step's midpoint, and gave cosines of
                // 0.9979-0.9988 where macOS (Accelerate) gave 0.9994-0.9999.
                assert!(cosine > 0.995, "{stem} {key}: cosine {cosine}");
            } else {
                assert!(cosine > 0.999999, "{stem} {key}: cosine {cosine}");
                assert!(max_abs < 1e-4, "{stem} {key}: max |diff| {max_abs}");
            }
        }
        checked += 1;
    }
    assert!(checked > 0, "no <stem>.py.json with a clip in {fixtures}");
}
