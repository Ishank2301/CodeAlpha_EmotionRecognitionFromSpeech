import {MAX_BYTES, SAMPLE_RATE, HOP, WINDOW, features, normalize, readWave, synthetic} from './features.mjs';
const el = id => document.getElementById(id);
const canvas = el('chart'), ctx = canvas.getContext('2d');
let data, sequence = 0;

function draw() {
  const frame = Number(el('frame').value);
  const {rms, zcr} = features(data, frame);
  el('position').textContent = (frame + 1) + ' of 130 · ' + (frame * HOP / SAMPLE_RATE).toFixed(3) + ' s';
  el('rms').textContent = rms.toFixed(5);
  el('zcr').textContent = zcr.toFixed(5);
  el('energy').value = rms;
  el('rate').value = zcr;
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#68dfc6';
  for (let i = 0; i < w; i++) {
    let min = 0, max = 0;
    for (let j = Math.floor(i * data.length / w); j < Math.floor((i + 1) * data.length / w); j++) {
      min = Math.min(min, data[j]);
      max = Math.max(max, data[j]);
    }
    ctx.fillRect(i, (1 - max) * h / 2, 1, Math.max(2, (max - min) * h / 2));
  }
  const x = frame * HOP * w / data.length, width = WINDOW * w / data.length;
  ctx.fillStyle = '#f5c57f55';
  ctx.fillRect(x - width / 2, 0, width, h);
  ctx.fillStyle = '#f5c57f';
  ctx.fillRect(x, 0, 3, h);
}

function show(samples, name, duration) {
  data = samples;
  el('source').textContent = name;
  const change = duration < 3 ? ' · zero-padded' : duration > 3 ? ' · trimmed' : '';
  el('summary').textContent = duration.toFixed(2) + ' s input' + change + ' → 3 s · 22,050 Hz mono';
  el('frame').value = 36;
  el('error').textContent = '';
  draw();
}
function sample() {
  sequence++;
  el('file').value = '';
  show(synthetic(), 'Synthetic noise bursts', 3);
}
el('file').onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  const ticket = ++sequence;
  try {
    if (!file.size || file.size > MAX_BYTES) throw Error('Select a nonempty WAV file up to 8 MiB.');
    const wave = readWave(await file.arrayBuffer());
    const samples = await normalize(wave);
    if (ticket === sequence) show(samples, file.name, wave.duration);
  } catch (error) {
    if (ticket !== sequence) return;
    el('file').value = '';
    el('error').textContent = error.message + ' The previous signal is still shown.';
  }
};
el('frame').oninput = draw;
el('sample').onclick = sample;
sample();
