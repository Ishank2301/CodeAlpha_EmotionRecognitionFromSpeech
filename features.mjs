export const SAMPLE_RATE = 22050, LENGTH = 3 * SAMPLE_RATE, HOP = 512, WINDOW = 2048;
export const MAX_BYTES = 8 * 1024 * 1024;

export function readWave(buffer) {
  const view = new DataView(buffer);
  const size = view.byteLength;
  const word = i => view.getUint16(i, true);
  const dword = i => view.getUint32(i, true);
  const tag = i => String.fromCharCode(...new Uint8Array(buffer, i, 4));
  if (size > MAX_BYTES || size < 44 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE' || dword(4) + 8 !== size)
    throw Error('Choose a complete WAV file up to 8 MiB.');
  let channels, rate, offset, bytes;
  for (let i = 12; i + 8 <= size;) {
    const id = tag(i), len = dword(i + 4);
    i += 8;
    if (i + len > size) throw Error('Truncated WAV data.');
    if (id === 'fmt ') {
      if (len < 16 || word(i) !== 1 || word(i + 14) !== 16)
        throw Error('Convert the clip to 16-bit PCM WAV first.');
      channels = word(i + 2);
      rate = dword(i + 4);
      if (![1, 2].includes(channels) || rate < 8000 || rate > 96000 || word(i + 12) !== 2 * channels)
        throw Error('Choose mono or stereo PCM at 8–96 kHz.');
    }
    if (id === 'data') { offset = i; bytes = len; }
    i += len + (len % 2);
  }
  if (!rate || !bytes || bytes % (2 * channels)) throw Error('Missing or invalid PCM data.');
  const frames = bytes / (2 * channels);
  const samples = new Float32Array(Math.min(frames, 3 * rate));
  for (let i = 0; i < samples.length; i++) {
    for (let ch = 0; ch < channels; ch++) {
      samples[i] += view.getInt16(offset + 2 * (i * channels + ch), true) / (32768 * channels);
    }
  }
  return {samples, rate, duration: frames / rate};
}

export async function normalize({samples, rate}) {
  const output = new Float32Array(LENGTH);
  if (rate === SAMPLE_RATE) {
    output.set(samples.subarray(0, LENGTH));
    return output;
  }
  const count = Math.min(LENGTH, Math.ceil(samples.length * SAMPLE_RATE / rate));
  const offline = new OfflineAudioContext(1, count, SAMPLE_RATE);
  const source = offline.createBufferSource();
  source.buffer = offline.createBuffer(1, samples.length, rate);
  source.buffer.copyToChannel(samples, 0);
  source.connect(offline.destination);
  source.start();
  output.set((await offline.startRendering()).getChannelData(0));
  return output;
}

// librosa defaults center both windows. RMS pads zeros and ZCR repeats edge samples.
export function features(samples, frame) {
  let energy = 0, crossings = 0, previous;
  const start = frame * HOP - WINDOW / 2;
  for (let i = start; i < start + WINDOW; i++) {
    const value = samples[i] ?? 0;
    energy += value * value;
    const sign = samples[Math.max(0, Math.min(i, samples.length - 1))] < -1e-10;
    if (i !== start && sign !== previous) crossings++;
    previous = sign;
  }
  return {rms: Math.sqrt(energy / WINDOW), zcr: crossings / WINDOW};
}

export function synthetic() {
  // Four bursts of deterministic filtered noise with silent gaps. No recording or playback.
  let seed = 42, prev = 0;
  return Float32Array.from({length: LENGTH}, (_, i) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const x = i / LENGTH * 4;
    const gain = Math.max(0, 1 - Math.abs(x % 1 - .42) * 2.9);
    const a = .15 + .22 * Math.floor(x);
    prev += a * (seed / 2147483648 - 1 - prev);
    return prev * gain;
  });
}
