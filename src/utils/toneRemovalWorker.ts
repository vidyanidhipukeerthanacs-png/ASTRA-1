/// <reference lib="webworker" />
import {
  encodeMp3ArrayBuffer,
  encodeWavArrayBuffer,
  removeSteadyTones,
} from './toneRemoval';
import type { AudioToneRemovalResult } from '../types';

export interface ToneRemovalWorkerRequest {
  channels: Float32Array[];
  sampleRate: number;
}

export type ToneRemovalWorkerMessage =
  | { type: 'progress'; progress: number; message: string }
  | {
      type: 'done';
      wavBuffer: ArrayBuffer;
      mp3Buffer: ArrayBuffer;
      processedPeak: number;
      report: AudioToneRemovalResult;
    }
  | { type: 'error'; error: string };

self.onmessage = (event: MessageEvent<ToneRemovalWorkerRequest>) => {
  try {
    const { channels, sampleRate } = event.data;
    const result = removeSteadyTones(channels, sampleRate, (progress, message) => {
      self.postMessage({ type: 'progress', progress, message } satisfies ToneRemovalWorkerMessage);
    });

    const wavBuffer = encodeWavArrayBuffer(result.channels, sampleRate);
    self.postMessage({
      type: 'progress',
      progress: 96,
      message: 'Encoding MP3 from processed audio...',
    } satisfies ToneRemovalWorkerMessage);

    const mp3Buffer = encodeMp3ArrayBuffer(result.channels, sampleRate, 192);

    let processedPeak = 0;
    for (const ch of result.channels) {
      for (let i = 0; i < ch.length; i++) {
        const a = Math.abs(ch[i]);
        if (a > processedPeak) processedPeak = a;
      }
    }

    const msg: ToneRemovalWorkerMessage = {
      type: 'done',
      wavBuffer,
      mp3Buffer,
      processedPeak,
      report: result.report,
    };
    (self as DedicatedWorkerGlobalScope).postMessage(msg, [wavBuffer, mp3Buffer]);
  } catch (err: any) {
    self.postMessage({
      type: 'error',
      error: err?.message || String(err),
    } satisfies ToneRemovalWorkerMessage);
  }
};
