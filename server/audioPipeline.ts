import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { ai, audioAi, isGeminiConfigured } from './gemini';

const ALLOWED_VOICES = ['Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'] as const;
type AllowedVoice = (typeof ALLOWED_VOICES)[number];

interface SilentSegment {
  startSample: number;
  endSample: number;
  startSec: number;
  endSec: number;
  durationMs: number;
  isEdge: boolean;
  hasSignalBefore: boolean;
  hasSignalAfter: boolean;
  abruptStart: boolean;
  abruptEnd: boolean;
  beforeRms: number;
  afterRms: number;
  kind: 'edge_silence' | 'short_dropout' | 'long_silence';
}

interface GapDecision {
  startSec: number;
  endSec: number;
  classification: 'missing_speech' | 'natural_pause' | 'non_speech_dropout';
  generatedText: string;
  voice: AllowedVoice;
  style: string;
  confidence: number;
  reason: string;
}

function runPython(args: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    const py = spawn('python3', args);
    let stdout = '';
    let stderr = '';
    py.stdout.on('data', (chunk) => { stdout += chunk.toString(); });
    py.stderr.on('data', (chunk) => { stderr += chunk.toString(); });
    py.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(stderr.trim() || `Python exited with code ${code}`));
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

export async function runAiAudioPipeline(
  inputPath: string,
  resultsDir: string,
  fileId: string,
  originalFileName: string
): Promise<any> {
  const scriptPath = path.resolve(process.cwd(), 'scripts/audio_restoration.py');

  // Step 1: Adaptive DSP cleanup + silent/dropout map + short-dropout waveform bridging
  const rawOut = await runPython([scriptPath, inputPath, resultsDir, fileId]);
  const baseResult = JSON.parse(rawOut);
  if (!baseResult.success) {
    throw new Error(baseResult.error || 'Audio DSP pipeline failed.');
  }

  const evalWavPath: string | undefined = baseResult.eval_wav_path;
  const silentSegments: SilentSegment[] = baseResult.initial_stats?.silent_segments || [];
  const longSilences = silentSegments.filter(
    (s) => s.kind === 'long_silence' && !s.isEdge && s.durationMs >= 180
  );
  const allSegments: any[] = [...(baseResult.repaired_segments || [])];

  let transcript = '';
  let reconstructedTranscript = '';
  let speakerProfile = '';
  let aiSpeechCount = 0;
  let naturalPausesPreserved = 0;
  let harmonicBridgesApplied = 0;
  let aiUsed = false;
  let aiNotes = '';

  const canUseAi =
    isGeminiConfigured() &&
    evalWavPath &&
    fs.existsSync(evalWavPath) &&
    fs.statSync(evalWavPath).size < 14 * 1024 * 1024; // stay safely under inline audio limits

  if (canUseAi && evalWavPath) {
    const audioB64 = fs.readFileSync(evalWavPath).toString('base64');

    // Step 2: Real Speech Transcription via gemini-3.5-transcribe
    try {
      const tr = await audioAi.interactions.create({
        model: 'gemini-3.5-transcribe',
        input: [
          { type: 'audio', data: audioB64, mime_type: 'audio/wav' },
          {
            type: 'text',
            text: 'Transcribe all spoken words verbatim. If there is no speech (only tones, static, music, or silence), reply with exactly NO_SPEECH.',
          },
        ],
        store: false,
      });
      const txt = (tr.output_text || '').trim();
      if (txt && txt.toUpperCase() !== 'NO_SPEECH') {
        transcript = txt;
        aiUsed = true;
      }
    } catch (err: any) {
      console.warn('gemini-3.5-transcribe warning:', err?.message || err);
    }

    // Step 3: If there are long silent regions, classify each as missing_speech vs natural_pause vs non_speech_dropout
    if (longSilences.length > 0) {
      const segSummaries = longSilences.map((s) => ({
        startSec: s.startSec,
        endSec: s.endSec,
        durationMs: s.durationMs,
        hasSignalBefore: s.hasSignalBefore,
        hasSignalAfter: s.hasSignalAfter,
        abruptStart: s.abruptStart,
        abruptEnd: s.abruptEnd,
      }));

      try {
        const analysis = await ai.interactions.create({
          model: 'gemini-helium',
          input: [
            { type: 'audio', data: audioB64, mime_type: 'audio/wav' },
            {
              type: 'text',
              text:
                `You are an audio forensics and speech restoration AI. Listen carefully to this audio clip.\n` +
                `Transcript (may have gaps): ${transcript || '(no speech detected yet)'}\n` +
                `Detected silent intervals (non-edge, >=180ms):\n${JSON.stringify(segSummaries, null, 2)}\n\n` +
                `For EACH silent interval:\n` +
                `- Classify as "missing_speech" ONLY if spoken words were genuinely cut off, dropped out, or missing mid-thought/mid-sentence.\n` +
                `- Classify as "natural_pause" if it is a normal breathing pause, sentence break, or intentional silence (leave untouched!).\n` +
                `- Classify as "non_speech_dropout" if the audio is a non-speech signal (like radio telemetry tone, carrier beep, music) that abruptly cut out.\n` +
                `For every "missing_speech" segment:\n` +
                `- Provide a SHORT, natural, contextually plausible missing phrase (strictly sized to fit inside durationMs — typically 1 to 4 words per second). Never invent unrelated topics or random words.\n` +
                `- Pick the closest voice from: Puck (neutral/energetic male), Charon (deep/calm male), Kore (clear/neutral female), Fenrir (warm/strong male), Zephyr (soft/bright female).\n` +
                `- Provide concise speaking style instructions matching the speaker's tone, pace, and acoustic feel.\n` +
                `Also return speakerProfile and reconstructedTranscript (the full sentence with missing words inserted inside [AI: ...] brackets if any were added).`,
            },
          ],
          response_format: {
            type: 'text',
            mime_type: 'application/json',
            schema: {
              type: 'object',
              properties: {
                hasSpeech: { type: 'boolean' },
                speakerProfile: { type: 'string' },
                reconstructedTranscript: { type: 'string' },
                decisions: {
                  type: 'array',
                  items: {
                    type: 'object',
                    properties: {
                      startSec: { type: 'number' },
                      endSec: { type: 'number' },
                      classification: {
                        type: 'string',
                        enum: ['missing_speech', 'natural_pause', 'non_speech_dropout'],
                      },
                      generatedText: { type: 'string' },
                      voice: {
                        type: 'string',
                        enum: ['Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr'],
                      },
                      style: { type: 'string' },
                      confidence: { type: 'number' },
                      reason: { type: 'string' },
                    },
                    required: [
                      'startSec',
                      'endSec',
                      'classification',
                      'generatedText',
                      'voice',
                      'style',
                      'confidence',
                      'reason',
                    ],
                  },
                },
              },
              required: ['hasSpeech', 'speakerProfile', 'reconstructedTranscript', 'decisions'],
            },
          },
          generation_config: { thinking_level: 'low' },
          store: false,
        });

        const parsed = JSON.parse((analysis.output_text || '{}').trim());
        aiUsed = true;
        speakerProfile = parsed.speakerProfile || '';
        reconstructedTranscript = parsed.reconstructedTranscript || transcript;

        const decisions: GapDecision[] = Array.isArray(parsed.decisions) ? parsed.decisions : [];
        const splicePlanItems: any[] = [];
        const tempTtsFiles: string[] = [];

        for (let i = 0; i < decisions.length; i++) {
          const dec = decisions[i];
          const durMs = Math.round(Math.max(0, (dec.endSec - dec.startSec) * 1000));

          if (dec.classification === 'natural_pause') {
            naturalPausesPreserved++;
            allSegments.push({
              startSec: Number(dec.startSec.toFixed(3)),
              endSec: Number(dec.endSec.toFixed(3)),
              durationMs: durMs,
              type: 'natural_pause_preserved',
              label: 'Natural Pause Preserved',
              reason: dec.reason || 'Natural speech pause or intentional silence retained untouched.',
            });
            continue;
          }

          if (dec.classification === 'non_speech_dropout') {
            splicePlanItems.push({
              mode: 'harmonic_bridge',
              startSec: dec.startSec,
              endSec: dec.endSec,
              reason: dec.reason || 'Abrupt non-speech signal dropout repaired via phase-locked synthesis.',
            });
            continue;
          }

          if (dec.classification === 'missing_speech' && dec.generatedText && dec.generatedText.trim().length > 0) {
            const voice: AllowedVoice = ALLOWED_VOICES.includes(dec.voice) ? dec.voice : 'Charon';
            const cleanText = dec.generatedText.trim();
            const ttsWavPath = path.join(resultsDir, `${fileId}_tts_${i}.wav`);

            try {
              const tts = await audioAi.interactions.create({
                model: 'gemini-3.8-flash-lite-tts',
                input: [
                  {
                    type: 'text',
                    text: cleanText,
                    annotations: [
                      {
                        type: 'speech_metadata',
                        style: dec.style || 'Clear, natural conversational voice matching the surrounding speaker',
                      },
                    ],
                  },
                ],
                response_format: { type: 'audio' },
                generation_config: {
                  speech_config: [{ language: 'en-US', voice }],
                },
                store: false,
              });

              const b64Out = tts.output_audio?.data;
              if (b64Out) {
                fs.writeFileSync(ttsWavPath, Buffer.from(b64Out, 'base64'));
                tempTtsFiles.push(ttsWavPath);
                splicePlanItems.push({
                  mode: 'ai_generated_speech',
                  startSec: dec.startSec,
                  endSec: dec.endSec,
                  ttsWavPath,
                  generatedText: cleanText,
                  voice,
                  confidence: Math.round(
                    Math.max(
                      15,
                      Math.min(
                        95,
                        dec.confidence > 0 && dec.confidence <= 1
                          ? dec.confidence * 100
                          : dec.confidence || 62
                      )
                    )
                  ),
                  reason: dec.reason || 'Missing speech segment reconstructed contextually by AI.',
                });
              }
            } catch (ttsErr: any) {
              console.warn('TTS segment synthesis failed:', ttsErr?.message || ttsErr);
            }
          }
        }

        // Step 4: Splice AI-generated speech and/or harmonic bridges into the cleaned base WAV
        if (splicePlanItems.length > 0) {
          const planPath = path.join(resultsDir, `${fileId}_splice_plan.json`);
          fs.writeFileSync(planPath, JSON.stringify({ segments: splicePlanItems }, null, 2));

          try {
            const spliceOut = await runPython([
              scriptPath,
              '--splice',
              baseResult.wav_path,
              planPath,
              resultsDir,
              fileId,
            ]);
            const spliced = JSON.parse(spliceOut);
            if (spliced.success) {
              baseResult.wav_size = spliced.wav_size;
              baseResult.mp3_size = spliced.mp3_size;
              baseResult.post_stats = spliced.post_stats;
              aiSpeechCount = spliced.ai_speech_segments_generated || 0;
              harmonicBridgesApplied = spliced.harmonic_bridges_applied || 0;
              allSegments.push(...(spliced.applied_segments || []));
            }
          } finally {
            safeUnlink(planPath);
            for (const f of tempTtsFiles) safeUnlink(f);
          }
        }
      } catch (err: any) {
        console.warn('AI speech gap analysis warning:', err?.message || err);
        aiNotes = 'AI gap analysis unavailable; DSP restoration and waveform bridging applied.';
      }
    }
  } else if (longSilences.length > 0) {
    // Offline fallback: bridge ONLY abrupt non-speech dropouts (leave gentle natural pauses untouched!)
    const abruptOnes = longSilences.filter((s) => s.abruptStart && s.abruptEnd && s.hasSignalBefore && s.hasSignalAfter);
    const pauses = longSilences.filter((s) => !(s.abruptStart && s.abruptEnd && s.hasSignalBefore && s.hasSignalAfter));
    naturalPausesPreserved = pauses.length;
    for (const p of pauses) {
      allSegments.push({
        startSec: p.startSec,
        endSec: p.endSec,
        durationMs: p.durationMs,
        type: 'natural_pause_preserved',
        label: 'Natural Pause Preserved',
        reason: 'Retained untouched because boundary tapered gently without abrupt dropout signature.',
      });
    }
    if (abruptOnes.length > 0) {
      const planPath = path.join(resultsDir, `${fileId}_splice_plan.json`);
      fs.writeFileSync(
        planPath,
        JSON.stringify({
          segments: abruptOnes.map((s) => ({
            mode: 'harmonic_bridge',
            startSec: s.startSec,
            endSec: s.endSec,
            reason: 'Abrupt dropout bridged via phase-locked waveform continuation.',
          })),
        })
      );
      try {
        const spliceOut = await runPython([scriptPath, '--splice', baseResult.wav_path, planPath, resultsDir, fileId]);
        const spliced = JSON.parse(spliceOut);
        if (spliced.success) {
          baseResult.wav_size = spliced.wav_size;
          baseResult.mp3_size = spliced.mp3_size;
          baseResult.post_stats = spliced.post_stats;
          harmonicBridgesApplied = spliced.harmonic_bridges_applied || 0;
          allSegments.push(...(spliced.applied_segments || []));
        }
      } finally {
        safeUnlink(planPath);
      }
    }
  }

  safeUnlink(evalWavPath);

  allSegments.sort((a, b) => a.startSec - b.startSec);

  const initSnr = baseResult.metrics.initialSnrDb;
  const restoredSnr = baseResult.post_stats?.snr_db ?? baseResult.metrics.restoredSnrDb;
  const snrGain = baseResult.metrics.isCleanSignal ? 0.0 : Number(Math.max(0, restoredSnr - initSnr).toFixed(1));
  const totalBridged = (baseResult.metrics.shortGapsBridged || 0) + harmonicBridgesApplied;

  const methodParts: string[] = [];
  if (baseResult.metrics.isCleanSignal && aiSpeechCount === 0 && totalBridged === 0) {
    methodParts.push('Pristine Signal Preservation');
  } else {
    methodParts.push('Adaptive Spectral DSP Restoration (FFmpeg)');
    if (totalBridged > 0) methodParts.push('Phase-Locked Waveform Gap Bridging');
    if (aiSpeechCount > 0) methodParts.push('AI Speech Inpainting (Gemini Transcribe + Context + TTS)');
    else if (aiUsed && transcript) methodParts.push('AI Speech Verification (Gemini Transcribe)');
  }

  const methodUsed = methodParts.join(' + ');

  return {
    success: true,
    file_id: fileId,
    input_metadata: baseResult.input_metadata,
    method_used: methodUsed,
    transcript: transcript || undefined,
    reconstructed_transcript: reconstructedTranscript || transcript || undefined,
    speaker_profile: speakerProfile || undefined,
    segments: allSegments,
    ai_notes:
      aiSpeechCount > 0
        ? `${aiSpeechCount} missing speech segment(s) were contextually synthesized by AI (marked [AI-Generated]). Exact original lost words cannot be guaranteed.`
        : aiNotes || undefined,
    wav_path: baseResult.wav_path,
    mp3_path: baseResult.mp3_path,
    wav_size: baseResult.wav_size,
    mp3_size: baseResult.mp3_size,
    wavDownloadUrl: `/api/download/audio/${fileId}/wav`,
    mp3DownloadUrl: `/api/download/audio/${fileId}/mp3`,
    originalFileName,
    metrics: {
      ...baseResult.metrics,
      restoredSnrDb: restoredSnr,
      snrGainDb: snrGain,
      thdPercent: baseResult.post_stats?.thd_percent ?? baseResult.metrics.thdPercent,
      spectralFlatness: baseResult.post_stats?.spectral_flatness ?? baseResult.metrics.spectralFlatness,
      dropoutsInterpolated: totalBridged + aiSpeechCount,
      shortGapsBridged: totalBridged,
      aiSpeechSegmentsGenerated: aiSpeechCount,
      naturalPausesPreserved,
      aiModelUsed: aiUsed,
      transcript: transcript || undefined,
      reconstructedTranscript: reconstructedTranscript || transcript || undefined,
      speakerProfile: speakerProfile || undefined,
      segments: allSegments,
    },
  };
}
