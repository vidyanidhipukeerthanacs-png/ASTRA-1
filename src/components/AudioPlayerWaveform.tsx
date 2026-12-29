import React, { useEffect, useRef, useState } from 'react';
import { Play, Pause } from 'lucide-react';

interface AudioPlayerWaveformProps {
  label: string;
  blob: Blob;
  highlightColor?: string;
  /** Optional shared peak scale across original & processed players so removed tones visibly shrink. */
  sharedMaxAmplitude?: number;
}

export const AudioPlayerWaveform: React.FC<AudioPlayerWaveformProps> = ({
  label,
  blob,
  highlightColor = '#06b6d4',
  sharedMaxAmplitude,
}) => {
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [decodeError, setDecodeError] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [waveData, setWaveData] = useState<number[]>([]);
  const [ownMax, setOwnMax] = useState<number>(1);

  useEffect(() => {
    let cancelled = false;
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setDecodeError(null);

    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audioRef.current = audio;

    audio.onloadedmetadata = () => {
      if (!cancelled && Number.isFinite(audio.duration)) {
        setDuration(audio.duration);
      }
    };

    audio.ontimeupdate = () => {
      if (!cancelled) setCurrentTime(audio.currentTime);
    };

    audio.onended = () => {
      if (!cancelled) {
        setIsPlaying(false);
        setCurrentTime(0);
      }
    };

    // Decode waveform peaks directly from the exact Blob's PCM samples
    const decodeWaveform = async () => {
      let audioCtx: AudioContext | null = null;
      try {
        const arrayBuffer = await blob.arrayBuffer();
        const AudioCtxCtor = window.AudioContext || (window as any).webkitAudioContext;
        audioCtx = new AudioCtxCtor();
        const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
        if (cancelled) return;

        if (audioBuffer.duration > 0) {
          setDuration(audioBuffer.duration);
        }

        const numCh = audioBuffer.numberOfChannels;
        const len = audioBuffer.length;
        const bars = 120;
        const step = Math.max(1, Math.floor(len / bars));
        const peaks: number[] = [];
        let maxFound = 0;

        const chData: Float32Array[] = [];
        for (let c = 0; c < numCh; c++) chData.push(audioBuffer.getChannelData(c));

        for (let b = 0; b < bars; b++) {
          const start = b * step;
          const end = Math.min(len, start + step);
          let max = 0;
          for (let i = start; i < end; i++) {
            let sum = 0;
            for (let c = 0; c < numCh; c++) sum += chData[c][i];
            const v = Math.abs(sum / numCh);
            if (v > max) max = v;
          }
          if (max > maxFound) maxFound = max;
          peaks.push(max);
        }

        setOwnMax(maxFound > 1e-5 ? maxFound : 1);
        setWaveData(peaks);
      } catch (err: any) {
        if (!cancelled) {
          setDecodeError(err?.message || 'Could not decode waveform.');
          setWaveData([]);
        }
      } finally {
        if (audioCtx) {
          audioCtx.close().catch(() => {});
        }
      }
    };

    decodeWaveform();

    return () => {
      cancelled = true;
      audio.pause();
      audio.src = '';
      URL.revokeObjectURL(url);
    };
  }, [blob]);

  // Draw waveform canvas using shared peak scale when provided
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (waveData.length === 0) return;

    const scalePeak =
      sharedMaxAmplitude && sharedMaxAmplitude > 1e-5 ? sharedMaxAmplitude : ownMax;
    const barWidth = w / waveData.length;
    const progress = duration > 0 ? currentTime / duration : 0;
    const activeIndex = Math.floor(progress * waveData.length);

    waveData.forEach((rawVal, idx) => {
      const normalized = Math.min(1, rawVal / scalePeak);
      const barH = Math.max(1.5, normalized * h * 0.9);
      const x = idx * barWidth + 0.5;
      const y = (h - barH) / 2;

      ctx.fillStyle = idx <= activeIndex ? highlightColor : 'rgba(148, 163, 184, 0.28)';
      ctx.beginPath();
      ctx.roundRect(x, y, Math.max(1.5, barWidth - 1.2), barH, 1);
      ctx.fill();
    });
  }, [waveData, currentTime, duration, highlightColor, sharedMaxAmplitude, ownMax]);

  const togglePlay = () => {
    if (!audioRef.current) return;
    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
    } else {
      audioRef.current
        .play()
        .then(() => setIsPlaying(true))
        .catch(() => setIsPlaying(false));
    }
  };

  const formatTime = (secs: number) => {
    if (!Number.isFinite(secs) || secs < 0) return '0:00';
    const m = Math.floor(secs / 60);
    const s = Math.floor(secs % 60);
    return `${m}:${s < 10 ? '0' : ''}${s}`;
  };

  return (
    <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80 flex flex-col gap-2">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-slate-300">{label}</span>
        <span className="font-mono text-slate-400 tabular-nums">
          {formatTime(currentTime)} / {formatTime(duration)}
        </span>
      </div>

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={togglePlay}
          aria-label={`${isPlaying ? 'Pause' : 'Play'} ${label}`}
          className="w-9 h-9 rounded-lg bg-cyan-950/60 hover:bg-cyan-900/60 border border-cyan-500/30 text-cyan-300 flex items-center justify-center transition-colors shrink-0 cursor-pointer"
        >
          {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
        </button>

        {decodeError ? (
          <div className="w-full h-9 rounded bg-rose-950/30 border border-rose-500/30 px-2 flex items-center text-[11px] text-rose-300 truncate">
            Waveform error: {decodeError}
          </div>
        ) : (
          <canvas
            ref={canvasRef}
            width={360}
            height={44}
            className="w-full h-11 rounded bg-black/40"
          />
        )}
      </div>
    </div>
  );
};
