import {test} from 'node:test';
import assert from 'node:assert/strict';
import {features, normalize, readWave, synthetic, LENGTH, SAMPLE_RATE} from './web/features.mjs';

test('centered RMS and ZCR at edges and interior', () => {
  const ones = new Float32Array(LENGTH).fill(1);
  assert.deepEqual(features(ones, 0), {rms: Math.SQRT1_2, zcr: 0});
  const signal = ones.map((_, i) => i % 2 ? 1 : -1);
  assert.deepEqual(features(signal, 12), {rms: 1, zcr: 2047/2048});
  assert.deepEqual(features(signal, 0), {rms: Math.SQRT1_2, zcr: 1023/2048});
  assert.equal(synthetic().length, 66150);
});

test('pad or trim to exactly three seconds', async () => {
  const audio = n => normalize({rate:SAMPLE_RATE, samples:new Float32Array(n).fill(.5)});
  assert.equal((await audio(50))[50], 0);
  assert.equal((await audio(100000)).length, 66150);
});

test('reject empty or invalid RIFF payloads', () => {
  assert.throws(() => readWave(new ArrayBuffer(0)));
  assert.throws(() => readWave(new ArrayBuffer(50)));
});
