/**
 * Microphone recording to a 16-bit mono WAV, in the webview.
 *
 * MediaRecorder would give WebM/Opus or MP4/AAC depending on the engine; raw
 * samples from Web Audio give the same lossless file everywhere, at the
 * device's own rate (the engine resamples it the way the model was trained).
 */
export type Recording = {
  stop: () => Promise<Uint8Array>;
  cancel: () => void;
  /** Peak level of the last block, 0..1, for a level meter. */
  level: () => number;
  seconds: () => number;
};

export async function startRecording(): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  // ScriptProcessor is deprecated but available in every engine Tauri uses,
  // and needs no separate worklet module.
  const processor = context.createScriptProcessor(4096, 1, 1);
  const blocks: Float32Array[] = [];
  let peak = 0;
  let frames = 0;
  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    blocks.push(new Float32Array(input));
    frames += input.length;
    let max = 0;
    for (let i = 0; i < input.length; i += 1) max = Math.max(max, Math.abs(input[i]));
    peak = max;
  };
  source.connect(processor);
  // A processor only runs while connected to the destination; it outputs silence.
  processor.connect(context.destination);

  const close = () => {
    processor.disconnect();
    source.disconnect();
    stream.getTracks().forEach((track) => track.stop());
    void context.close();
  };

  return {
    level: () => peak,
    seconds: () => frames / context.sampleRate,
    cancel: close,
    stop: async () => {
      const rate = context.sampleRate;
      close();
      return encodeWav(blocks, rate);
    },
  };
}

function encodeWav(blocks: Float32Array[], sampleRate: number): Uint8Array {
  const length = blocks.reduce((sum, block) => sum + block.length, 0);
  const buffer = new ArrayBuffer(44 + length * 2);
  const view = new DataView(buffer);
  const text = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) view.setUint8(offset + i, value.charCodeAt(i));
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, length * 2, true);
  let offset = 44;
  for (const block of blocks) {
    for (let i = 0; i < block.length; i += 1) {
      const s = Math.max(-1, Math.min(1, block[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
  }
  return new Uint8Array(buffer);
}
