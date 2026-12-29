import test from 'node:test';
import assert from 'node:assert/strict';
import {
  FFT_SIZE,
  TONE_REMOVAL_METHOD,
  encodeMp3ArrayBuffer,
  encodeWavArrayBuffer,
  mixToMono,
  radix2Fft,
  removeSteadyTones,
} from './toneRemoval.ts';

function sineWave(freqHz: number, sampleRate: number, durationSec: number, amp = 0.5): Float32Array {
  const len = Math.floor(sampleRate * durationSec);
  const out = new Float32Array(len);
  const w = (2 * Math.PI * freqHz) / sampleRate;
  for (let i = 0; i < len; i++) {
    out[i] = amp * Math.sin(w * i);
  }
  return out;
}

function seededNoise(len: number, amp = 0.05, seed = 42): Float32Array {
  const out = new Float32Array(len);
  let s = seed >>> 0;
  for (let i = 0; i < len; i++) {
    s = (1664525 * s + 1013904223) >>> 0;
    out[i] = ((s / 0xffffffff) * 2 - 1) * amp;
  }
  return out;
}

function bandEnergyRatio(samples: Float32Array, sampleRate: number, targetFreq: number): number {
  // Goertzel-style DFT magnitude at targetFreq
  const n = samples.length;
  const w = (2 * Math.PI * targetFreq) / sampleRate;
  let re = 0;
  let im = 0;
  for (let i = 0; i < n; i++) {
    re += samples[i] * Math.cos(w * i);
    im -= samples[i] * Math.sin(w * i);
  }
  return Math.hypot(re, im) / (n * 0.5);
}

test('radix2Fft round-trip accurately reconstructs signal', () => {
  const re = new Float32Array(FFT_SIZE);
  const im = new Float32Array(FFT_SIZE);
  const orig = new Float32Array(FFT_SIZE);
  for (let i = 0; i < FFT_SIZE; i++) {
    const v = 0.6 * Math.sin((2 * Math.PI * 17 * i) / FFT_SIZE) + 0.3 * Math.cos((2 * Math.PI * 53 * i) / FFT_SIZE);
    re[i] = v;
    orig[i] = v;
  }
  radix2Fft(re, im, false);
  radix2Fft(re, im, true);

  let maxErr = 0;
  for (let i = 0; i < FFT_SIZE; i++) {
    maxErr = Math.max(maxErr, Math.abs(re[i] - orig[i]));
  }
  assert.ok(maxErr < 1e-5, `Expected max round-trip error < 1e-5, got ${maxErr}`);
});

test('removes pure 1000 Hz steady beep in silence with huge dB drop', () => {
  const sr = 16000;
  const beep = sineWave(1000, sr, 1.5, 0.5);
  const { channels, report } = removeSteadyTones([beep], sr);

  console.log('[pure-1k]', JSON.stringify(report));

  assert.equal(channels.length, 1);
  assert.equal(channels[0].length, beep.length);
  assert.equal(report.methodUsed, TONE_REMOVAL_METHOD);
  assert.equal(report.beepsRemoved, 1);
  const b = report.beeps[0];
  assert.ok(Math.abs(b.frequencyHz - 1000) <= 15, `Expected ~1000 Hz, got ${b.frequencyHz}`);
  assert.ok(b.startSec <= 0.2, `Expected startSec <= 0.2, got ${b.startSec}`);
  assert.ok(b.endSec >= 1.3, `Expected endSec >= 1.3, got ${b.endSec}`);
  assert.ok(b.afterDb <= b.beforeDb - 30, `Expected >= 30 dB reduction, got ${b.beforeDb} -> ${b.afterDb}`);

  const beforeAmp = bandEnergyRatio(beep, sr, 1000);
  const afterAmp = bandEnergyRatio(channels[0], sr, 1000);
  assert.ok(afterAmp < beforeAmp * 0.02, `1000 Hz amp did not drop enough: ${beforeAmp} -> ${afterAmp}`);
});

test('removes off-bin-centered 1003.9 Hz steady beep (worst-case leakage)', () => {
  const sr = 16000;
  // 1003.90625 Hz is bin 128.5 at 16kHz / 2048 FFT
  const freq = 128.5 * (sr / FFT_SIZE);
  const beep = sineWave(freq, sr, 1.5, 0.5);
  const { channels, report } = removeSteadyTones([beep], sr);

  console.log('[half-bin-1003.9]', JSON.stringify(report));

  assert.equal(report.beepsRemoved, 1, `Expected 1 beep, got ${report.beepsRemoved}`);
  const b = report.beeps[0];
  assert.ok(Math.abs(b.frequencyHz - freq) <= 15, `Expected ~${freq} Hz, got ${b.frequencyHz}`);
  assert.ok(b.afterDb <= b.beforeDb - 25, `Expected >= 25 dB drop, got ${b.beforeDb} -> ${b.afterDb}`);

  const beforeAmp = bandEnergyRatio(beep, sr, freq);
  const afterAmp = bandEnergyRatio(channels[0], sr, freq);
  assert.ok(afterAmp < beforeAmp * 0.05, `Off-bin amp did not drop enough: ${beforeAmp} -> ${afterAmp}`);
});

test('removes steady beep mixed with broadband noise and frequency sweep while preserving sweep', () => {
  const sr = 16000;
  const dur = 2.0;
  const len = Math.floor(sr * dur);
  const sig = seededNoise(len, 0.03, 7);
  // Add steady 1000 Hz beep from 0.4s to 1.6s
  const start = Math.floor(0.4 * sr);
  const end = Math.floor(1.6 * sr);
  for (let i = start; i < end; i++) {
    sig[i] += 0.4 * Math.sin((2 * Math.PI * 1000 * i) / sr);
  }
  // Add fast speech-like linear chirp sweeping 250 Hz -> 2800 Hz across 2s
  for (let i = 0; i < len; i++) {
    const t = i / sr;
    const phase = 2 * Math.PI * (250 * t + 0.5 * ((2800 - 250) / dur) * t * t);
    sig[i] += 0.2 * Math.sin(phase);
  }

  const { channels, report } = removeSteadyTones([sig], sr);
  console.log('[beep+noise+chirp]', JSON.stringify(report));

  assert.equal(report.beepsRemoved, 1, `Expected only steady beep detected, got ${report.beepsRemoved}`);
  const b = report.beeps[0];
  assert.ok(Math.abs(b.frequencyHz - 1000) <= 15, `Expected ~1000 Hz, got ${b.frequencyHz}`);
  assert.ok(b.afterDb <= b.beforeDb - 20, `Expected >= 20 dB drop, got ${b.beforeDb} -> ${b.afterDb}`);

  // Verify chirp region outside the beep (0.0s - 0.35s) is well preserved
  let origEnergy = 0;
  let outEnergy = 0;
  const checkEnd = Math.floor(0.35 * sr);
  for (let i = 0; i < checkEnd; i++) {
    origEnergy += sig[i] * sig[i];
    outEnergy += channels[0][i] * channels[0][i];
  }
  const ratio = outEnergy / origEnergy;
  assert.ok(ratio > 0.75, `Non-beep region lost too much energy (ratio=${ratio.toFixed(3)})`);
});

test('detects and removes two simultaneous steady tones (440 Hz + 1350 Hz)', () => {
  const sr = 16000;
  const a = sineWave(440, sr, 1.4, 0.35);
  const b = sineWave(1350, sr, 1.4, 0.35);
  const mixed = new Float32Array(a.length);
  const noise = seededNoise(a.length, 0.015, 99);
  for (let i = 0; i < a.length; i++) {
    mixed[i] = a[i] + b[i] + noise[i];
  }

  const { channels, report } = removeSteadyTones([mixed], sr);
  console.log('[two-tones]', JSON.stringify(report));

  assert.equal(report.beepsRemoved, 2, `Expected 2 beeps, got ${report.beepsRemoved}`);
  const freqs = report.beeps.map((x) => x.frequencyHz).sort((x, y) => x - y);
  assert.ok(Math.abs(freqs[0] - 440) <= 15, `Expected ~440 Hz, got ${freqs[0]}`);
  assert.ok(Math.abs(freqs[1] - 1350) <= 15, `Expected ~1350 Hz, got ${freqs[1]}`);
  for (const tone of report.beeps) {
    assert.ok(tone.afterDb <= tone.beforeDb - 20, `Tone ${tone.frequencyHz} Hz insufficient drop: ${tone.beforeDb} -> ${tone.afterDb}`);
  }
  assert.ok(bandEnergyRatio(channels[0], sr, 440) < bandEnergyRatio(mixed, sr, 440) * 0.1);
  assert.ok(bandEnergyRatio(channels[0], sr, 1350) < bandEnergyRatio(mixed, sr, 1350) * 0.1);
});

test('reports zero beeps for short 0.15s tone and broadband noise only', () => {
  const sr = 16000;
  const len = Math.floor(sr * 1.5);
  const sig = seededNoise(len, 0.05, 123);
  const shortStart = Math.floor(0.5 * sr);
  const shortEnd = Math.floor(0.65 * sr); // 0.15s < 0.3s
  for (let i = shortStart; i < shortEnd; i++) {
    sig[i] += 0.45 * Math.sin((2 * Math.PI * 1000 * i) / sr);
  }

  const resShort = removeSteadyTones([sig], sr);
  console.log('[short-0.15s]', JSON.stringify(resShort.report));
  assert.equal(resShort.report.beepsRemoved, 0, `Expected 0 beeps for 0.15s tone, got ${resShort.report.beepsRemoved}`);

  const noiseOnly = seededNoise(len, 0.08, 456);
  const resNoise = removeSteadyTones([noiseOnly], sr);
  console.log('[noise-only]', JSON.stringify(resNoise.report));
  assert.equal(resNoise.report.beepsRemoved, 0, `Expected 0 beeps for noise only, got ${resNoise.report.beepsRemoved}`);
});

test('preserves stereo channel count, exact length, and removes beep from both channels', () => {
  const sr = 44100;
  const dur = 1.5;
  const len = Math.floor(sr * dur);
  const left = seededNoise(len, 0.02, 11);
  const right = seededNoise(len, 0.02, 22);
  for (let i = 0; i < len; i++) {
    const beep = 0.35 * Math.sin((2 * Math.PI * 880 * i) / sr);
    left[i] += beep;
    right[i] += beep;
  }

  const { channels, report } = removeSteadyTones([left, right], sr);
  console.log('[stereo-44.1k]', JSON.stringify(report));

  assert.equal(channels.length, 2);
  assert.equal(channels[0].length, len);
  assert.equal(channels[1].length, len);
  assert.equal(report.channels, 2);
  assert.equal(report.beepsRemoved, 1);
  assert.ok(Math.abs(report.beeps[0].frequencyHz - 880) <= 25);
  assert.ok(bandEnergyRatio(channels[0], sr, 880) < bandEnergyRatio(left, sr, 880) * 0.1);
  assert.ok(bandEnergyRatio(channels[1], sr, 880) < bandEnergyRatio(right, sr, 880) * 0.1);
});

test('encodeWavArrayBuffer and encodeMp3ArrayBuffer output valid audio containers', () => {
  const sr = 16000;
  const mono = sineWave(440, sr, 0.5, 0.25);
  const stereo = [mono, sineWave(660, sr, 0.5, 0.25)];

  // WAV check
  const wav = encodeWavArrayBuffer(stereo, sr);
  const view = new DataView(wav);
  const riff = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  const wave = String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11));
  assert.equal(riff, 'RIFF');
  assert.equal(wave, 'WAVE');
  assert.equal(view.getUint16(22, true), 2); // channels
  assert.equal(view.getUint32(24, true), sr); // sampleRate
  assert.equal(view.getUint16(34, true), 16); // bitsPerSample
  assert.equal(view.getUint32(40, true), mono.length * 2 * 2); // exact PCM byte length
  assert.equal(wav.byteLength, 44 + mono.length * 2 * 2);

  // MP3 check
  const mp3 = encodeMp3ArrayBuffer(stereo, sr, 192);
  const bytes = new Uint8Array(mp3);
  assert.ok(bytes.byteLength > 1000, `Expected non-empty MP3, got ${bytes.byteLength} bytes`);
  const hasSync = (bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0) ||
    (bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33); // ID3
  assert.ok(hasSync, `MP3 missing valid sync/ID3 header: 0x${bytes[0].toString(16)} 0x${bytes[1].toString(16)}`);

  // Mono helper sanity check
  const mixed = mixToMono(stereo);
  assert.equal(mixed.length, mono.length);
});

test('removes steady carriers from built-in ASTRA sample damaged audio while ignoring 0.25s blip', () => {
  // Mirrors generateSampleDamagedAudio() in src/utils/sampleData.ts (16kHz, 3.5s)
  const sr = 16000;
  const dur = 3.5;
  const len = Math.floor(sr * dur);
  const data = new Float32Array(len);
  let lastOut = 0;
  let s = 12345 >>> 0;
  for (let i = 0; i < len; i++) {
    const t = i / sr;
    s = (1664525 * s + 1013904223) >>> 0;
    const white = (s / 0xffffffff) * 2 - 1;
    lastOut = (lastOut + 0.02 * white) / 1.02;
    const hiss = lastOut * 0.4 + white * 0.08;
    const carrierHum = 0.2 * Math.sin(2 * Math.PI * 640 * t) + 0.1 * Math.sin(2 * Math.PI * 320 * t);
    let quindar = 0;
    if (t >= 0.6 && t <= 0.85) {
      quindar = 0.45 * Math.sin(2 * Math.PI * 1200 * t);
    }
    data[i] = Math.max(-0.99, Math.min(0.99, hiss + carrierHum + quindar));
  }

  const { channels, report } = removeSteadyTones([data], sr);
  console.log('[astra-sample]', JSON.stringify(report));

  assert.equal(report.beepsRemoved, 2, `Expected 640 Hz + 320 Hz carriers removed (not 0.25s 1200 Hz blip), got ${JSON.stringify(report.beeps)}`);
  const freqs = report.beeps.map((b) => b.frequencyHz).sort((a, b) => a - b);
  assert.ok(Math.abs(freqs[0] - 320) <= 15, `Expected ~320 Hz, got ${freqs[0]}`);
  assert.ok(Math.abs(freqs[1] - 640) <= 15, `Expected ~640 Hz, got ${freqs[1]}`);
  assert.ok(bandEnergyRatio(channels[0], sr, 640) < bandEnergyRatio(data, sr, 640) * 0.15);
  assert.ok(bandEnergyRatio(channels[0], sr, 320) < bandEnergyRatio(data, sr, 320) * 0.15);
});
