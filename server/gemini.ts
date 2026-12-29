import { GoogleGenAI } from '@google/genai';

/**
 * Shared server-side Gemini clients.
 * - `ai`: general multimodal analysis (gemini-helium)
 * - `audioAi`: v1beta client required for gemini-3.5-transcribe & gemini-3.8-flash-lite-tts
 */
export const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    timeout: 90_000,
    headers: { 'User-Agent': 'aistudio-build' },
  },
});

export const audioAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: 'v1beta',
  httpOptions: {
    timeout: 90_000,
    headers: { 'User-Agent': 'aistudio-build' },
  },
});

export function isGeminiConfigured(): boolean {
  return Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim().length > 0);
}
