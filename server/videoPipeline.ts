import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { ai, isGeminiConfigured } from './gemini';

export interface VideoAiDetectedRegion {
  frameIndex: number;
  label: string;
  ymin: number; // 0..1000
  xmin: number; // 0..1000
  ymax: number; // 0..1000
  xmax: number; // 0..1000
  confidence: number;
  damageType: string;
}

export interface VideoAiAnalysis {
  aiModelUsed: boolean;
  sceneSummary: string;
  detectedSubjects: string[];
  hasFacesOrPeople: boolean;
  aiRegions: VideoAiDetectedRegion[];
  limitationsNote: string;
}

function runCmd(cmd: string, args: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    const proc = spawn(cmd, args);
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (d) => { stdout += d.toString(); });
    proc.stderr.on('data', (d) => { stderr += d.toString(); });
    proc.on('close', (code) => {
      if (code !== 0) {
        const cleanErr = stderr.trim().replace(/^(Error:\s*)+/i, '');
        reject(new Error(cleanErr || `${cmd} exited with code ${code}`));
      } else {
        resolve(stdout.trim());
      }
    });
  });
}

function safeUnlink(p?: string) {
  if (!p) return;
  try {
    if (fs.existsSync(p)) fs.unlinkSync(p);
  } catch {}
}

async function probeQuickMeta(inputPath: string): Promise<{ duration: number; fps: number; width: number; height: number }> {
  const raw = await runCmd('ffprobe', [
    '-v', 'error',
    '-probesize', '20M',
    '-analyzeduration', '20M',
    '-show_entries', 'stream=width,height,coded_width,coded_height,avg_frame_rate,r_frame_rate,duration,codec_type:format=duration',
    '-of', 'json',
    inputPath,
  ]);
  const data = JSON.parse(raw);
  const streams: any[] = Array.isArray(data.streams) ? data.streams : [];
  const v = streams.find((s) => s.codec_type === 'video');
  const hasAudio = streams.some((s) => s.codec_type === 'audio');
  if (!v) {
    throw new Error(
      hasAudio
        ? 'No video stream found in uploaded file (appears to be audio-only).'
        : 'No video stream found in uploaded file.'
    );
  }
  const duration = parseFloat(v.duration || data.format?.duration || '2.0') || 2.0;
  const rateStr = v.avg_frame_rate || v.r_frame_rate || '24/1';
  let fps = 24;
  if (rateStr.includes('/')) {
    const [n, d] = rateStr.split('/').map(Number);
    if (d > 0 && n > 0) fps = n / d;
  } else if (parseFloat(rateStr) > 0) {
    fps = parseFloat(rateStr);
  }
  if (!Number.isFinite(fps) || fps < 1 || fps > 60) fps = 24;
  return {
    duration: Math.max(0.2, duration),
    fps,
    width: Number(v.width || v.coded_width) || 640,
    height: Number(v.height || v.coded_height) || 360,
  };
}

async function extractKeyframes(
  inputPath: string,
  outDir: string,
  fileId: string,
  duration: number,
  fps: number,
  count = 4
): Promise<{ path: string; timeSec: number; approxFrameIndex: number }[]> {
  const frames: { path: string; timeSec: number; approxFrameIndex: number }[] = [];
  const safeDur = Math.max(0.2, duration);
  const fracs = count === 1 ? [0.5] : [0.15, 0.38, 0.62, 0.85].slice(0, count);

  for (let i = 0; i < fracs.length; i++) {
    const t = Math.min(Math.max(0, safeDur * fracs[i]), Math.max(0, safeDur - 0.05));
    const outPath = path.join(outDir, `${fileId}_kf_${i}.jpg`);
    try {
      await runCmd('ffmpeg', [
        '-y', '-v', 'error',
        '-ss', t.toFixed(3),
        '-i', inputPath,
        '-frames:v', '1',
        '-vf', 'scale=min(480\\,iw):-2',
        '-q:v', '5',
        outPath,
      ]);
      if (fs.existsSync(outPath) && fs.statSync(outPath).size > 200) {
        frames.push({
          path: outPath,
          timeSec: Number(t.toFixed(2)),
          approxFrameIndex: Math.max(0, Math.round(t * fps)),
        });
      }
    } catch {}
  }
  return frames;
}

export async function runAiVideoPipeline(
  inputPath: string,
  resultsDir: string,
  fileId: string,
  originalFileName: string
): Promise<any> {
  const scriptPath = path.resolve(process.cwd(), 'scripts/video_restoration.py');
  const meta = await probeQuickMeta(inputPath);

  const aiAnalysis: VideoAiAnalysis = {
    aiModelUsed: false,
    sceneSummary: 'Space/video telemetry sequence inspected with multi-modal optical-flow damage detection.',
    detectedSubjects: [],
    hasFacesOrPeople: false,
    aiRegions: [],
    limitationsNote:
      'Reconstructed using dense local-block bidirectional optical-flow motion compensation and crisp exemplar synthesis. Exact original details in regions missing across every frame cannot be recovered without external generative video-inpainting models (GPU/paid API).',
  };

  let tempRegionsPath: string | null = null;
  const keyframes = await extractKeyframes(inputPath, resultsDir, fileId, meta.duration, meta.fps, 2);

  try {
    if (isGeminiConfigured() && keyframes.length > 0) {
      const inputs: any[] = [];
      keyframes.forEach((kf, idx) => {
        const b64 = fs.readFileSync(kf.path).toString('base64');
        inputs.push({
          type: 'text',
          text: `Keyframe ${idx} (timestamp ${kf.timeSec}s, approximate frame index ${kf.approxFrameIndex}):`,
        });
        inputs.push({
          type: 'image',
          data: b64,
          mime_type: 'image/jpeg',
        });
      });

      inputs.push({
        type: 'text',
        text:
          `You are a forensic video restoration analyst inspecting ${keyframes.length} keyframes from an uploaded video.\n` +
          `1. Briefly describe the scene content and key subjects (e.g., spacecraft, planets, stars, people, faces, ground equipment).\n` +
          `2. Note whether human faces or people appear.\n` +
          `3. ONLY flag GENUINELY corrupted/damaged/missing regions such as:\n` +
          `   - black dropout blocks/bars or missing rectangles\n` +
          `   - white saturation streaks or flashes\n` +
          `   - solid colored chroma/glitch tear blocks (magenta/green/cyan)\n` +
          `   - severely pixelated macroblock corruption patches\n` +
          `   - artificial corrupted bands obscuring faces or objects\n` +
          `   DO NOT flag normal dark deep-space sky, shadows, or naturally clean areas!\n` +
          `4. Return normalized boxes [ymin, xmin, ymax, xmax] on a 0..1000 scale with keyframeIndex (0..${keyframes.length - 1}), damageType, label, and confidence (0..100). If no obvious localized corruption appears in a keyframe, return an empty damagedRegions list.`,
      });

      try {
        let timer: ReturnType<typeof setTimeout> | undefined;
        const visionPromise = ai.interactions.create({
          model: 'gemini-helium',
          input: inputs,
          response_format: {
            type: 'text',
            mime_type: 'application/json',
            schema: {
              type: 'object',
              properties: {
                sceneSummary: { type: 'string' },
                detectedSubjects: { type: 'array', items: { type: 'string' } },
                hasFacesOrPeople: { type: 'boolean' },
                damagedRegions: {
                  type: 'array',
                  items: {
                    type: 'object',
                    properties: {
                      keyframeIndex: { type: 'integer' },
                      label: { type: 'string' },
                      damageType: { type: 'string' },
                      ymin: { type: 'number' },
                      xmin: { type: 'number' },
                      ymax: { type: 'number' },
                      xmax: { type: 'number' },
                      confidence: { type: 'number' },
                    },
                    required: ['keyframeIndex', 'label', 'damageType', 'ymin', 'xmin', 'ymax', 'xmax', 'confidence'],
                  },
                },
              },
              required: ['sceneSummary', 'detectedSubjects', 'hasFacesOrPeople', 'damagedRegions'],
            },
          },
          generation_config: { thinking_level: 'low' },
          store: false,
        });
        visionPromise.catch(() => {});

        const timeoutPromise = new Promise<never>((_, reject) => {
          timer = setTimeout(
            () => reject(new Error('Vision inspection timed out (20s); proceeding with local optical-flow engine.')),
            20_000
          );
        });
        const resp = await Promise.race([visionPromise, timeoutPromise]).finally(() => {
          if (timer) clearTimeout(timer);
        });

        const parsed = JSON.parse((resp.output_text || '{}').trim());
        aiAnalysis.aiModelUsed = true;
        if (parsed.sceneSummary) aiAnalysis.sceneSummary = parsed.sceneSummary;
        if (Array.isArray(parsed.detectedSubjects)) aiAnalysis.detectedSubjects = parsed.detectedSubjects.slice(0, 8);
        aiAnalysis.hasFacesOrPeople = Boolean(parsed.hasFacesOrPeople);

        const rawRegions = Array.isArray(parsed.damagedRegions) ? parsed.damagedRegions : [];
        const validRegions: VideoAiDetectedRegion[] = [];
        for (const r of rawRegions) {
          const kf = keyframes[Math.max(0, Math.min(keyframes.length - 1, Number(r.keyframeIndex) || 0))];
          const ymin = Math.max(0, Math.min(999, Number(r.ymin)));
          const xmin = Math.max(0, Math.min(999, Number(r.xmin)));
          const ymax = Math.max(ymin + 5, Math.min(1000, Number(r.ymax)));
          const xmax = Math.max(xmin + 5, Math.min(1000, Number(r.xmax)));
          const areaFrac = ((ymax - ymin) / 1000) * ((xmax - xmin) / 1000);
          const conf = Number(r.confidence) || 0;
          // Guard against noisy full-frame boxes or low-confidence guesses
          if (conf >= 55 && areaFrac >= 0.002 && areaFrac <= 0.45 && kf) {
            validRegions.push({
              frameIndex: kf.approxFrameIndex,
              label: String(r.label || 'Corrupted region'),
              ymin: Math.round(ymin),
              xmin: Math.round(xmin),
              ymax: Math.round(ymax),
              xmax: Math.round(xmax),
              confidence: Math.round(conf),
              damageType: String(r.damageType || 'corrupted_region'),
            });
          }
        }
        aiAnalysis.aiRegions = validRegions;

        if (aiAnalysis.hasFacesOrPeople) {
          aiAnalysis.limitationsNote =
            'Human face(s) detected: undamaged facial details are preserved bit-for-bit, and occluded parts are aligned from neighboring clean frames using local optical-flow motion vectors. Note that fully missing facial details occluded across every frame cannot be recreated identically without a dedicated GPU/paid generative video model.';
        }
      } catch (aiErr: any) {
        console.warn('Gemini video keyframe analysis warning:', aiErr?.message || aiErr);
      }
    }

    if (aiAnalysis.aiRegions.length > 0) {
      tempRegionsPath = path.join(resultsDir, `${fileId}_ai_regions.json`);
      fs.writeFileSync(tempRegionsPath, JSON.stringify({ regions: aiAnalysis.aiRegions }, null, 2));
    }

    // Run Python + C++17 dense local-block optical-flow & exemplar engine
    const pyArgs = [scriptPath, inputPath, resultsDir, fileId];
    if (tempRegionsPath) {
      pyArgs.push('--regions', tempRegionsPath);
    }

    const stdoutData = await runCmd('python3', pyArgs);
    const result = JSON.parse(stdoutData);

    if (!result.success) {
      throw new Error(result.error || 'Video restoration engine returned failure.');
    }

    result.aiAnalysis = aiAnalysis;
    result.mp4DownloadUrl = `/api/download/video/${fileId}/mp4`;
    result.overlayMp4DownloadUrl = `/api/download/video/${fileId}/overlay`;
    result.originalFileName = originalFileName;
    if (Array.isArray(result.limitations) && aiAnalysis.limitationsNote) {
      result.limitations.push(aiAnalysis.limitationsNote);
    }
    return result;
  } finally {
    for (const kf of keyframes) safeUnlink(kf.path);
    if (tempRegionsPath) safeUnlink(tempRegionsPath);
  }
}
