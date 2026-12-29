export type ModalityType = 'image' | 'video' | 'audio' | 'text';

export interface FrameDamageRecord {
  frameIndex: number;
  timestampSec: number;
  hasDamage: boolean;
  damagePercent: number;
  damagedPixels: number;
  anomalyType:
    | 'telemetry_dropout'
    | 'scanline_loss'
    | 'sensor_saturation'
    | 'cosmic_glitch'
    | 'chroma_glitch'
    | 'macroblock_corruption'
    | 'frame_dropout'
    | 'nominal';
  recoveryMethod?: 'nominal' | 'temporal_flow' | 'hybrid_temporal_exemplar' | 'exemplar_estimated';
  temporalRecoveredPct?: number;
  exemplarRecoveredPct?: number;
  sharpnessRatio?: number;
  boundingBox?: { minX: number; minY: number; maxX: number; maxY: number } | null;
  originalThumbnailUrl: string;
  reconstructedThumbnailUrl: string;
  maskThumbnailUrl: string;
}

export interface VideoAiRegion {
  frameIndex: number;
  label: string;
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
  confidence: number;
  damageType: string;
}

export interface VideoAiAnalysis {
  aiModelUsed: boolean;
  sceneSummary: string;
  detectedSubjects: string[];
  hasFacesOrPeople: boolean;
  aiRegions: VideoAiRegion[];
  limitationsNote: string;
}

export interface VideoMetrics {
  psnrDb: number;
  ssim: number;
  temporalContinuity: number; // percentage 0..100
  sharpnessRatio?: number;
  maskCoveragePercent?: number;
  flickerInsideMask?: number;
  flickerOutsideMask?: number;
}

export interface VideoReconstructionResult {
  reconstructedBlob: Blob;
  reconstructedUrl: string;
  damageOverlayBlob?: Blob;
  damageOverlayUrl?: string;
  totalFrames: number;
  corruptedFrames: number;
  durationMs: number;
  methodUsed: string;
  damagedFramesList: FrameDamageRecord[];
  metrics: VideoMetrics;
  limitations: string[];
  status: string;
  aiAnalysis?: VideoAiAnalysis;
}

export interface TextRestorationItem {
  id: string;
  tokenIndex: number;
  originalSegment: string;
  restoredSegment: string;
  status: 'restored' | 'uncertain' | 'unknown_value';
  confidence: number; // percentage 0..100
  category: 'telemetry_value' | 'lexical_word' | 'acronym' | 'symbol' | 'contextual_gap';
  explanation: string;
}

export interface AudioSegmentInfo {
  startSec: number;
  endSec: number;
  durationMs: number;
  type:
    | 'ai_generated_speech'
    | 'short_dropout_bridged'
    | 'bridged_short_gap'
    | 'harmonic_bridge'
    | 'natural_pause_preserved';
  label: string;
  generatedText?: string;
  voice?: string;
  confidence?: number;
  reason?: string;
}

export interface AudioMetrics {
  initialSnrDb: number;
  restoredSnrDb: number;
  snrGainDb: number;
  thdPercent: number;
  spectralFlatness: number;
  clicksRemoved: number;
  dropoutsInterpolated: number;
  humAttenuatedDb: number;
  clippingCorrectedSamples: number;
  isCleanSignal: boolean;
  channels: number;
  sampleRate: number;
  durationSec: number;
  wavDownloadUrl?: string;
  mp3DownloadUrl?: string;
  shortGapsBridged?: number;
  aiSpeechSegmentsGenerated?: number;
  naturalPausesPreserved?: number;
  aiModelUsed?: boolean;
  transcript?: string;
  reconstructedTranscript?: string;
  speakerProfile?: string;
  segments?: AudioSegmentInfo[];
}

export interface DetectedBeep {
  frequencyHz: number;
  startSec: number;
  endSec: number;
  beforeDb: number;
  afterDb: number;
}

export interface AudioToneRemovalResult {
  beepsRemoved: number;
  beeps: DetectedBeep[];
  passesRun: number;
  sampleRate: number;
  channels: number;
  durationSec: number;
  processingTimeMs: number;
  methodUsed: string;
}

export interface ReconstructionReport {
  id: string;
  modality: ModalityType;
  fileName: string;
  fileSizeBytes: number;
  damageDescription: string;
  damagedAreaPercent?: number; // For images/video
  damageMetrics?: {
    droppedFrames?: number;
    corruptedSamples?: number;
    damagedWordsCount?: number;
  };
  reconstructionSummary: string;
  methodUsed: string;
  measuredTimeMs: number;
  disclaimer: string;
  timestamp: number;
  videoMetrics?: VideoMetrics;
  audioMetrics?: AudioMetrics;
  audioToneReport?: AudioToneRemovalResult;
  textItems?: TextRestorationItem[];
}

export interface HistoryItem {
  id: string;
  modality: ModalityType;
  fileName: string;
  timestamp: number;
  methodUsed: string;
  report: ReconstructionReport;
  originalBlob?: Blob;
  reconstructedBlob?: Blob;
  originalUrl?: string;
  reconstructedUrl?: string;
  originalText?: string;
  reconstructedText?: string;
  highlightedIndices?: number[];
  videoMetrics?: VideoMetrics;
  audioMetrics?: AudioMetrics;
  audioToneReport?: AudioToneRemovalResult;
  damagedFramesList?: FrameDamageRecord[];
  textItems?: TextRestorationItem[];
}

