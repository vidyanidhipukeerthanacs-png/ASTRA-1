/**
 * ASTRA Browser-Native Spectral Steady-Tone Removal Engine
 *
 * Algorithm:
 * 1) Mix decoded channels to mono for detection.
 * 2) STFT with periodic Hann window, FFT size 2048, hop size 512 (radix-2 Cooley-Tukey FFT).
 * 3) For each frame and frequency bin, compute background magnitude as the median of magnitudes
 *    in the ±25 neighbouring bins excluding the centre ±3 bins.
 * 4) Mark a bin "tonal" when mag > ratioThreshold * background (default 30x).
 * 5) Keep only tonal cells belonging to steady tones that stay on the same frequency (±1 bin)
 *    for at least 0.3 seconds. Widen marked cells by ±2 bins.
 * 6) Replace magnitude in marked cells with the local background level while preserving phase.
 *    Leave all other cells untouched. Apply the mono-detected mask to every channel.
 * 7) Rebuild via inverse STFT overlap-add normalized by the squared Hann window sum,
 *    trimmed strictly to the original sample length.
 * 8) Verify by re-running detection on the result. If any steady tone remains > 15x its
 *    background, repeat removal with the threshold halved (up to 3 total passes).
 * 9) Apply mild spectral gating hiss reduction strictly outside the removed beep cells.
 * 10) Measure real before/after levels (dBFS) for every detected beep.
 */

import { Mp3Encoder } from '@breezystack/lamejs';
import type { AudioToneRemovalResult, DetectedBeep } from '../types';

export const TONE_REMOVAL_METHOD = 'Tone removal (spectral), offline in the browser';
export const FFT_SIZE = 2048;
export const HOP_SIZE = 512;
export const NUM_BINS = FFT_SIZE / 2 + 1; // 1025
const NEIGHBOR_RADIUS = 25;
const EXCLUDE_RADIUS = 3;
const INITIAL_THRESHOLD = 30.0;
const VERIFY_THRESHOLD = 15.0;
const MIN_DURATION_SEC = 0.3;
const WIDEN_BINS = 2;
const MAX_PASSES = 3;
const MAG_FLOOR = 1e-6;
const MIN_TONAL_MAG = 1e-4; // prevents flagging pure digital silence dust

const round1 = (n: number): number => Math.round(n * 10) / 10;

// Precomputed Hann window and radix-2 FFT tables
const HANN_WINDOW = new Float32Array(FFT_SIZE);
for (let n = 0; n < FFT_SIZE; n++) {
  HANN_WINDOW[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / FFT_SIZE));
}

const BIT_REV = new Uint32Array(FFT_SIZE);
{
  const bits = Math.log2(FFT_SIZE) | 0;
  for (let i = 0; i < FFT_SIZE; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV[i] = r;
  }
}

// Precomputed cosine/sine tables for iterative radix-2 FFT
const COS_TABLE: Float32Array[] = [];
const SIN_TABLE: Float32Array[] = [];
for (let size = 2; size <= FFT_SIZE; size <<= 1) {
  const half = size >> 1;
  const c = new Float32Array(half);
  const s = new Float32Array(half);
  for (let k = 0; k < half; k++) {
    const angle = (-2 * Math.PI * k) / size;
    c[k] = Math.cos(angle);
    s[k] = Math.sin(angle);
  }
  COS_TABLE.push(c);
  SIN_TABLE.push(s);
}

/**
 * In-place iterative radix-2 Cooley-Tukey FFT / IFFT.
 */
export function radix2Fft(real: Float32Array, imag: Float32Array, inverse: boolean): void {
  const n = FFT_SIZE;

  // Bit-reversal permutation
  for (let i = 0; i < n; i++) {
    const j = BIT_REV[i];
    if (j > i) {
      const tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      const ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
  }

  let stage = 0;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const cosT = COS_TABLE[stage];
    const sinT = SIN_TABLE[stage];
    const sinSign = inverse ? -1 : 1;

    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const evenIdx = start + k;
        const oddIdx = evenIdx + half;
        const wr = cosT[k];
        const wi = sinSign * sinT[k];
        const tr = wr * real[oddIdx] - wi * imag[oddIdx];
        const ti = wr * imag[oddIdx] + wi * real[oddIdx];
        real[oddIdx] = real[evenIdx] - tr;
        imag[oddIdx] = imag[evenIdx] - ti;
        real[evenIdx] += tr;
        imag[evenIdx] += ti;
      }
    }
    stage++;
  }

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      real[i] *= invN;
      imag[i] *= invN;
    }
  }
}

/**
 * Convert an unnormalized single-sided Hann-windowed FFT bin magnitude into dBFS.
 * For a unit-amplitude sine wave centered on a bin, Hann coherent gain = FFT_SIZE / 4.
 */
function magToDbFs(mag: number): number {
  const amp = mag / (FFT_SIZE / 4);
  return 20 * Math.log10(Math.max(amp, 1e-6));
}

/**
 * Mix multi-channel audio down to mono Float32Array.
 */
export function mixToMono(channels: Float32Array[]): Float32Array {
  if (channels.length === 0) return new Float32Array(0);
  if (channels.length === 1) return channels[0].slice();
  const len = channels[0].length;
  const mono = new Float32Array(len);
  const invC = 1 / channels.length;
  for (let c = 0; c < channels.length; c++) {
    const ch = channels[c];
    for (let i = 0; i < len; i++) {
      mono[i] += ch[i] * invC;
    }
  }
  return mono;
}

function computeFrameCount(sampleLength: number): number {
  if (sampleLength <= 0) return 0;
  if (sampleLength <= FFT_SIZE) return 1;
  return Math.ceil((sampleLength - FFT_SIZE) / HOP_SIZE) + 1;
}

/**
 * Compute magnitude spectrogram (flat Float32Array of size numFrames * NUM_BINS).
 */
function computeMagnitudes(mono: Float32Array, numFrames: number): Float32Array {
  const mags = new Float32Array(numFrames * NUM_BINS);
  const re = new Float32Array(FFT_SIZE);
  const im = new Float32Array(FFT_SIZE);
  const len = mono.length;

  for (let f = 0; f < numFrames; f++) {
    const start = f * HOP_SIZE;
    for (let i = 0; i < FFT_SIZE; i++) {
      const idx = start + i;
      re[i] = idx < len ? mono[idx] * HANN_WINDOW[i] : 0;
      im[i] = 0;
    }
    radix2Fft(re, im, false);
    const base = f * NUM_BINS;
    for (let k = 0; k < NUM_BINS; k++) {
      mags[base + k] = Math.hypot(re[k], im[k]);
    }
  }
  return mags;
}

/**
 * Exact median of magnitudes in [k - 25 .. k + 25] excluding [k - 3 .. k + 3]
 * using insertion sort on a small reusable scratch buffer.
 */
function computeBackgroundMedianRow(
  mags: Float32Array,
  rowOffset: number,
  outBg: Float32Array,
  scratch: Float32Array
): void {
  for (let k = 0; k < NUM_BINS; k++) {
    const lo = k > NEIGHBOR_RADIUS ? k - NEIGHBOR_RADIUS : 0;
    const hi = k + NEIGHBOR_RADIUS < NUM_BINS ? k + NEIGHBOR_RADIUS : NUM_BINS - 1;
    const exLo = k - EXCLUDE_RADIUS;
    const exHi = k + EXCLUDE_RADIUS;

    let count = 0;
    for (let j = lo; j <= hi; j++) {
      if (j >= exLo && j <= exHi) continue;
      const v = mags[rowOffset + j];
      // Insertion sort into scratch[0..count]
      let p = count;
      while (p > 0 && scratch[p - 1] > v) {
        scratch[p] = scratch[p - 1];
        p--;
      }
      scratch[p] = v;
      count++;
    }

    let med = MAG_FLOOR;
    if (count > 0) {
      const mid = count >> 1;
      med = (count & 1) === 1 ? scratch[mid] : 0.5 * (scratch[mid - 1] + scratch[mid]);
      if (med < MAG_FLOOR) med = MAG_FLOOR;
    }
    outBg[k] = med;
  }
}

interface InternalBeep {
  minFrame: number;
  maxFrame: number;
  minBin: number;
  maxBin: number;
  frequencyHz: number;
  startSec: number;
  endSec: number;
  peakCells: Array<{ f: number; k: number }>;
  beforeDb: number;
  afterDb: number;
}

interface DetectionResult {
  mask: Uint8Array;
  beeps: InternalBeep[];
  bgMags: Float32Array;
}

/**
 * Run steady-tone detection on magnitude spectrogram.
 */
function detectSteadyTones(
  mags: Float32Array,
  numFrames: number,
  sampleRate: number,
  durationSec: number,
  ratioThreshold: number
): DetectionResult {
  const totalCells = numFrames * NUM_BINS;
  const tonal = new Uint8Array(totalCells);
  const bgMags = new Float32Array(totalCells);
  const rowBg = new Float32Array(NUM_BINS);
  const scratch = new Float32Array(NEIGHBOR_RADIUS * 2 + 1);

  for (let f = 0; f < numFrames; f++) {
    const off = f * NUM_BINS;
    computeBackgroundMedianRow(mags, off, rowBg, scratch);
    bgMags.set(rowBg, off);

    for (let k = 0; k < NUM_BINS; k++) {
      const m = mags[off + k];
      if (m > MIN_TONAL_MAG && m > ratioThreshold * rowBg[k]) {
        tonal[off + k] = 1;
      }
    }
  }

  // Step 1: Identify steady-frequency cells per bin.
  // A bin k is "steady" during a contiguous run of frames spanning >= MIN_DURATION_SEC
  // where a tonal cell stays within [k - 1, k + 1]. Fast sweeps/chirps and speech
  // move across bins quickly and therefore never persist in a single ±1 bin corridor.
  const steady = new Uint8Array(totalCells);
  const minFrames = Math.max(2, Math.ceil((MIN_DURATION_SEC * sampleRate) / HOP_SIZE));

  for (let k = 0; k < NUM_BINS; k++) {
    const kLo = k > 0 ? k - 1 : 0;
    const kHi = k + 1 < NUM_BINS ? k + 1 : NUM_BINS - 1;
    let runStart = -1;

    for (let f = 0; f <= numFrames; f++) {
      let active = false;
      if (f < numFrames) {
        const row = f * NUM_BINS;
        for (let bk = kLo; bk <= kHi; bk++) {
          if (tonal[row + bk]) {
            active = true;
            break;
          }
        }
      }

      if (active) {
        if (runStart < 0) runStart = f;
      } else if (runStart >= 0) {
        const runLen = f - runStart;
        if (runLen >= minFrames) {
          for (let rf = runStart; rf < f; rf++) {
            const rRow = rf * NUM_BINS;
            for (let bk = kLo; bk <= kHi; bk++) {
              if (tonal[rRow + bk]) {
                steady[rRow + bk] = 1;
              }
            }
          }
        }
        runStart = -1;
      }
    }
  }

  // Step 2: Group connected steady cells into individual beep entries.
  // Because Step 1 already discarded fast sweeps/chirps and short bursts, grouping
  // contiguous steady cells merges a tone's own leakage sidelobes into one beep entry.
  const visited = new Uint8Array(totalCells);
  const mask = new Uint8Array(totalCells);
  const beeps: InternalBeep[] = [];
  const queue: number[] = [];

  for (let f0 = 0; f0 < numFrames; f0++) {
    const rowOff = f0 * NUM_BINS;
    for (let k0 = 0; k0 < NUM_BINS; k0++) {
      const startIdx = rowOff + k0;
      if (!steady[startIdx] || visited[startIdx]) continue;

      queue.length = 0;
      queue.push(startIdx);
      visited[startIdx] = 1;

      let head = 0;
      let minF = f0;
      let maxF = f0;
      let minK = k0;
      let maxK = k0;
      let weightedBinSum = 0;
      let weightSum = 0;
      let peakMagSum = 0;
      const framePeakMag = new Map<number, { k: number; mag: number }>();

      while (head < queue.length) {
        const idx = queue[head++];
        const f = (idx / NUM_BINS) | 0;
        const k = idx - f * NUM_BINS;
        const m = mags[idx];
        const w = m * m;

        if (f < minF) minF = f;
        if (f > maxF) maxF = f;
        if (k < minK) minK = k;
        if (k > maxK) maxK = k;
        weightedBinSum += k * w;
        weightSum += w;

        const prevPeak = framePeakMag.get(f);
        if (!prevPeak || m > prevPeak.mag) {
          framePeakMag.set(f, { k, mag: m });
        }

        for (let df = -1; df <= 1; df++) {
          const nf = f + df;
          if (nf < 0 || nf >= numFrames) continue;
          const nRow = nf * NUM_BINS;
          for (let dk = -1; dk <= 1; dk++) {
            if (df === 0 && dk === 0) continue;
            const nk = k + dk;
            if (nk < 0 || nk >= NUM_BINS) continue;
            const nIdx = nRow + nk;
            if (steady[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              queue.push(nIdx);
            }
          }
        }
      }

      const spanSec = ((maxF - minF + 1) * HOP_SIZE) / sampleRate;
      if (spanSec < MIN_DURATION_SEC) continue;

      // Mark every cell in this steady tone component, widened by ±WIDEN_BINS
      for (let i = 0; i < queue.length; i++) {
        const idx = queue[i];
        const f = (idx / NUM_BINS) | 0;
        const k = idx - f * NUM_BINS;
        const mRow = f * NUM_BINS;
        const lo = k > WIDEN_BINS ? k - WIDEN_BINS : 0;
        const hi = k + WIDEN_BINS < NUM_BINS ? k + WIDEN_BINS : NUM_BINS - 1;
        for (let wk = lo; wk <= hi; wk++) {
          mask[mRow + wk] = 1;
        }
      }

      const peakCells: Array<{ f: number; k: number }> = [];
      framePeakMag.forEach((v, f) => {
        peakCells.push({ f, k: v.k });
        peakMagSum += v.mag;
      });
      const avgPeakMag = peakCells.length > 0 ? peakMagSum / peakCells.length : MAG_FLOOR;
      const weightedBin = weightSum > 0 ? weightedBinSum / weightSum : (minK + maxK) * 0.5;
      const freqHz = weightedBin * (sampleRate / FFT_SIZE);

      beeps.push({
        minFrame: minF,
        maxFrame: maxF,
        minBin: minK,
        maxBin: maxK,
        frequencyHz: freqHz,
        startSec: (minF * HOP_SIZE) / sampleRate,
        endSec: Math.min(durationSec, ((maxF + 1) * HOP_SIZE) / sampleRate),
        peakCells,
        beforeDb: magToDbFs(avgPeakMag),
        afterDb: magToDbFs(avgPeakMag),
      });
    }
  }

  return { mask, beeps, bgMags };
}

/**
 * Remove marked (frame, bin) cells from a single channel via STFT -> replace magnitude with
 * local background median keeping original phase -> ISTFT overlap-add normalized by window sum.
 */
function applyMaskToChannel(
  channel: Float32Array,
  mask: Uint8Array,
  numFrames: number
): Float32Array {
  const origLen = channel.length;
  const paddedLen = Math.max(origLen, (numFrames - 1) * HOP_SIZE + FFT_SIZE);
  const out = new Float32Array(paddedLen);
  const winSum = new Float32Array(paddedLen);

  const re = new Float32Array(FFT_SIZE);
  const im = new Float32Array(FFT_SIZE);
  const mags = new Float32Array(NUM_BINS);
  const bg = new Float32Array(NUM_BINS);
  const scratch = new Float32Array(NEIGHBOR_RADIUS * 2 + 1);

  for (let f = 0; f < numFrames; f++) {
    const start = f * HOP_SIZE;
    const mOff = f * NUM_BINS;

    // Check quickly if this frame even has any masked bins
    let hasAny = false;
    for (let k = 0; k < NUM_BINS; k++) {
      if (mask[mOff + k]) {
        hasAny = true;
        break;
      }
    }

    for (let i = 0; i < FFT_SIZE; i++) {
      const idx = start + i;
      re[i] = idx < origLen ? channel[idx] * HANN_WINDOW[i] : 0;
      im[i] = 0;
    }

    if (hasAny) {
      radix2Fft(re, im, false);
      for (let k = 0; k < NUM_BINS; k++) {
        mags[k] = Math.hypot(re[k], im[k]);
      }
      computeBackgroundMedianRow(mags, 0, bg, scratch);

      for (let k = 0; k < NUM_BINS; k++) {
        if (!mask[mOff + k]) continue;
        const oldMag = mags[k];
        const newMag = bg[k];
        if (oldMag > 1e-12) {
          const scale = newMag / oldMag;
          re[k] *= scale;
          im[k] *= scale;
        } else {
          re[k] = 0;
          im[k] = 0;
        }
        // Maintain Hermitian symmetry for real ISTFT output
        if (k > 0 && k < FFT_SIZE / 2) {
          const mk = FFT_SIZE - k;
          re[mk] = re[k];
          im[mk] = -im[k];
        }
      }

      radix2Fft(re, im, true);
    }

    for (let i = 0; i < FFT_SIZE; i++) {
      const w = HANN_WINDOW[i];
      out[start + i] += re[i] * w;
      winSum[start + i] += w * w;
    }
  }

  const trimmed = new Float32Array(origLen);
  for (let i = 0; i < origLen; i++) {
    trimmed[i] = winSum[i] > 1e-8 ? out[i] / winSum[i] : channel[i];
    if (trimmed[i] > 1) trimmed[i] = 1;
    else if (trimmed[i] < -1) trimmed[i] = -1;
  }
  return trimmed;
}

/**
 * Mild spectral gating hiss reduction strictly OUTSIDE the removed beep mask.
 */
function applyMildHissGate(
  channel: Float32Array,
  removedMask: Uint8Array,
  numFrames: number
): Float32Array {
  if (numFrames < 4) return channel;
  const origLen = channel.length;

  // Estimate per-bin noise floor as the 15th percentile magnitude across frames
  const binMags = computeMagnitudes(channel, numFrames);
  const floor = new Float32Array(NUM_BINS);
  const col = new Float32Array(numFrames);
  const p15Idx = Math.max(0, Math.floor(numFrames * 0.15));

  for (let k = 0; k < NUM_BINS; k++) {
    for (let f = 0; f < numFrames; f++) {
      col[f] = binMags[f * NUM_BINS + k];
    }
    col.sort();
    floor[k] = col[p15Idx];
  }

  const paddedLen = Math.max(origLen, (numFrames - 1) * HOP_SIZE + FFT_SIZE);
  const out = new Float32Array(paddedLen);
  const winSum = new Float32Array(paddedLen);
  const re = new Float32Array(FFT_SIZE);
  const im = new Float32Array(FFT_SIZE);

  for (let f = 0; f < numFrames; f++) {
    const start = f * HOP_SIZE;
    const mOff = f * NUM_BINS;
    for (let i = 0; i < FFT_SIZE; i++) {
      const idx = start + i;
      re[i] = idx < origLen ? channel[idx] * HANN_WINDOW[i] : 0;
      im[i] = 0;
    }

    radix2Fft(re, im, false);
    for (let k = 0; k < NUM_BINS; k++) {
      // Leave removed beep cells completely alone
      if (removedMask[mOff + k]) continue;
      const mag = Math.hypot(re[k], im[k]);
      const thresh = floor[k] * 1.4;
      if (thresh > MIN_TONAL_MAG && mag < thresh) {
        const gain = Math.max(0.55, mag / thresh);
        re[k] *= gain;
        im[k] *= gain;
        if (k > 0 && k < FFT_SIZE / 2) {
          const mk = FFT_SIZE - k;
          re[mk] = re[k];
          im[mk] = -im[k];
        }
      }
    }
    radix2Fft(re, im, true);

    for (let i = 0; i < FFT_SIZE; i++) {
      const w = HANN_WINDOW[i];
      out[start + i] += re[i] * w;
      winSum[start + i] += w * w;
    }
  }

  const trimmed = new Float32Array(origLen);
  for (let i = 0; i < origLen; i++) {
    trimmed[i] = winSum[i] > 1e-8 ? out[i] / winSum[i] : channel[i];
    if (trimmed[i] > 1) trimmed[i] = 1;
    else if (trimmed[i] < -1) trimmed[i] = -1;
  }
  return trimmed;
}

/**
 * Merge newly detected beeps with previously tracked beeps if they overlap in frequency & time
 * so residual sidelobes from subsequent passes don't create duplicate report entries.
 */
function mergeBeepLists(primary: InternalBeep[], secondary: InternalBeep[], freqTolHz: number): void {
  for (const s of secondary) {
    const match = primary.find(
      (p) =>
        Math.abs(p.frequencyHz - s.frequencyHz) <= freqTolHz &&
        s.startSec <= p.endSec + 0.15 &&
        s.endSec >= p.startSec - 0.15
    );
    if (match) {
      match.minFrame = Math.min(match.minFrame, s.minFrame);
      match.maxFrame = Math.max(match.maxFrame, s.maxFrame);
      match.startSec = Math.min(match.startSec, s.startSec);
      match.endSec = Math.max(match.endSec, s.endSec);
    } else {
      primary.push(s);
    }
  }
}

function measureAvgDb(mags: Float32Array, peakCells: Array<{ f: number; k: number }>): number {
  if (peakCells.length === 0) return -120;
  let sum = 0;
  for (let i = 0; i < peakCells.length; i++) {
    const { f, k } = peakCells[i];
    sum += mags[f * NUM_BINS + k];
  }
  return magToDbFs(sum / peakCells.length);
}

export interface ToneRemovalOutput {
  channels: Float32Array[];
  report: AudioToneRemovalResult;
}

/**
 * Full multi-pass steady-tone removal pipeline.
 */
export function removeSteadyTones(
  inputChannels: Float32Array[],
  sampleRate: number,
  onProgress?: (pct: number, message: string) => void
): ToneRemovalOutput {
  if (!inputChannels.length || inputChannels[0].length === 0) {
    throw new Error('Audio buffer contains no samples to analyse.');
  }
  if (!sampleRate || sampleRate <= 0) {
    throw new Error('Invalid audio sample rate.');
  }

  const tStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const numChannels = inputChannels.length;
  const origLen = inputChannels[0].length;
  const durationSec = origLen / sampleRate;
  const numFrames = computeFrameCount(origLen);
  const totalCells = numFrames * NUM_BINS;

  onProgress?.(10, 'Analysing audio...');

  const origMono = mixToMono(inputChannels);
  const origMags = computeMagnitudes(origMono, numFrames);

  // Pass 1: Detect steady tones (> 30x background for >= 0.3s)
  const trackedBeeps: InternalBeep[] = [];
  const globalRemovedMask = new Uint8Array(totalCells);
  let currentChannels: Float32Array[] = inputChannels.map((ch) => ch.slice());
  let passesRun = 0;

  onProgress?.(25, 'Analysing audio...');
  let detection = detectSteadyTones(origMags, numFrames, sampleRate, durationSec, INITIAL_THRESHOLD);
  const freqBinHz = sampleRate / FFT_SIZE;

  if (detection.beeps.length > 0) {
    mergeBeepLists(trackedBeeps, detection.beeps, freqBinHz * 3);
    for (let i = 0; i < totalCells; i++) {
      if (detection.mask[i]) globalRemovedMask[i] = 1;
    }

    // Apply pass 1 removal
    passesRun = 1;
    onProgress?.(40, `Removing ${trackedBeeps.length} steady tone(s) (pass 1 of ${MAX_PASSES})...`);
    currentChannels = currentChannels.map((ch) => applyMaskToChannel(ch, detection.mask, numFrames));

    // Verify & repeat with threshold halved up to MAX_PASSES total passes
    let threshold = INITIAL_THRESHOLD;
    while (passesRun < MAX_PASSES) {
      const checkMono = mixToMono(currentChannels);
      const checkMags = computeMagnitudes(checkMono, numFrames);
      const verify = detectSteadyTones(checkMags, numFrames, sampleRate, durationSec, VERIFY_THRESHOLD);

      if (verify.beeps.length === 0) break;

      threshold *= 0.5;
      passesRun++;
      onProgress?.(
        40 + (passesRun - 1) * 16,
        `Re-checking residual tones (pass ${passesRun} of ${MAX_PASSES})...`
      );
      const passDet =
        threshold === VERIFY_THRESHOLD
          ? verify
          : detectSteadyTones(checkMags, numFrames, sampleRate, durationSec, threshold);
      if (passDet.beeps.length === 0) break;

      mergeBeepLists(trackedBeeps, passDet.beeps, freqBinHz * 3);
      for (let i = 0; i < totalCells; i++) {
        if (passDet.mask[i]) globalRemovedMask[i] = 1;
      }
      currentChannels = currentChannels.map((ch) => applyMaskToChannel(ch, passDet.mask, numFrames));
    }
  } else {
    onProgress?.(55, 'No steady tones found. Applying gentle hiss reduction...');
  }

  // Mild hiss reduction strictly outside the removed beep cells
  onProgress?.(78, 'Applying mild hiss reduction outside removed tones...');
  currentChannels = currentChannels.map((ch) => applyMildHissGate(ch, globalRemovedMask, numFrames));

  // Measure REAL final before/after dB on the actual original and final processed audio
  const finalMono = mixToMono(currentChannels);
  const finalMags = computeMagnitudes(finalMono, numFrames);

  const beepsReport: DetectedBeep[] = trackedBeeps
    .map((b) => ({
      frequencyHz: round1(b.frequencyHz),
      startSec: round1(b.startSec),
      endSec: round1(b.endSec),
      beforeDb: round1(measureAvgDb(origMags, b.peakCells)),
      afterDb: round1(measureAvgDb(finalMags, b.peakCells)),
    }))
    .sort((a, b) => a.startSec - b.startSec || a.frequencyHz - b.frequencyHz);

  const tEnd = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const processingTimeMs = round1(Math.max(0.1, tEnd - tStart));

  onProgress?.(92, 'Encoding processed audio...');

  return {
    channels: currentChannels,
    report: {
      beepsRemoved: beepsReport.length,
      beeps: beepsReport,
      passesRun,
      sampleRate,
      channels: numChannels,
      durationSec: round1(durationSec),
      processingTimeMs,
      methodUsed: TONE_REMOVAL_METHOD,
    },
  };
}

/**
 * Encode multi-channel Float32Array PCM samples into a 16-bit PCM WAV ArrayBuffer.
 */
export function encodeWavArrayBuffer(channels: Float32Array[], sampleRate: number): ArrayBuffer {
  const numChannels = Math.max(1, channels.length);
  const numFrames = channels[0].length;
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = numFrames * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < numFrames; i++) {
    for (let c = 0; c < numChannels; c++) {
      const s = Math.max(-1, Math.min(1, channels[c][i]));
      const val = s < 0 ? s * 0x8000 : s * 0x7fff;
      view.setInt16(offset, val, true);
      offset += 2;
    }
  }
  return buffer;
}

/**
 * Encode multi-channel Float32Array PCM samples into a real MP3 ArrayBuffer offline using lamejs.
 */
export function encodeMp3ArrayBuffer(
  channels: Float32Array[],
  sampleRate: number,
  kbps = 192
): ArrayBuffer {
  const outChannels = channels.length >= 2 ? 2 : 1;
  const len = channels[0].length;
  const encoder = new Mp3Encoder(outChannels, sampleRate, kbps);
  const blockSize = 1152;
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  const leftAll = new Int16Array(len);
  const ch0 = channels[0];
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, ch0[i]));
    leftAll[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }

  let rightAll: Int16Array | undefined;
  if (outChannels === 2) {
    rightAll = new Int16Array(len);
    const ch1 = channels[1];
    for (let i = 0; i < len; i++) {
      const s = Math.max(-1, Math.min(1, ch1[i]));
      rightAll[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
  }

  for (let i = 0; i < len; i += blockSize) {
    const leftChunk = leftAll.subarray(i, i + blockSize);
    const mp3buf =
      outChannels === 2 && rightAll
        ? encoder.encodeBuffer(leftChunk, rightAll.subarray(i, i + blockSize))
        : encoder.encodeBuffer(leftChunk);
    if (mp3buf.length > 0) {
      chunks.push(mp3buf);
      totalBytes += mp3buf.length;
    }
  }

  const endBuf = encoder.flush();
  if (endBuf.length > 0) {
    chunks.push(endBuf);
    totalBytes += endBuf.length;
  }

  const merged = new Uint8Array(totalBytes);
  let pos = 0;
  for (const c of chunks) {
    merged.set(c, pos);
    pos += c.length;
  }
  return merged.buffer;
}
