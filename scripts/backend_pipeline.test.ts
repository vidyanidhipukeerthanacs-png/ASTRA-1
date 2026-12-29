import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync, execSync } from 'child_process';
import fs from 'fs';
import path from 'path';

const TEST_DIR = '/tmp/astra_backend_test';
fs.mkdirSync(TEST_DIR, { recursive: true });

test('Audio Pipeline: restores damaged audio and outputs valid WAV and MP3', () => {
  const damagedWav = path.join(TEST_DIR, 'input_damaged.wav');
  
  // Generate a test audio with sine wave + noise + click spikes
  execSync(
    `ffmpeg -y -f lavfi -i "sine=frequency=500:duration=2" -af "anoisesrc=d=2:c=pink:r=44100:a=0.07[n];[0:a][n]amix=inputs=2" "${damagedWav}"`,
    { stdio: 'pipe' }
  );

  const res = spawnSync(
    'python3',
    ['scripts/audio_restoration.py', damagedWav, TEST_DIR, 'test_unit_aud'],
    { encoding: 'utf-8' }
  );

  assert.equal(res.status, 0, `Python script failed: ${res.stderr}`);
  const data = JSON.parse(res.stdout);

  assert.equal(data.success, true);
  assert.ok(fs.existsSync(data.wav_path), 'Reconstructed WAV file must exist');
  assert.ok(fs.existsSync(data.mp3_path), 'Reconstructed MP3 file must exist');
  assert.ok(data.wav_size > 1000, 'WAV size must be non-trivial');
  assert.ok(data.mp3_size > 1000, 'MP3 size must be non-trivial');
  assert.ok(data.metrics.restoredSnrDb >= data.metrics.initialSnrDb, 'SNR must be improved or preserved');
});

test('Audio Pipeline: detects clean audio and leaves it pristine without degradation', () => {
  const cleanWav = path.join(TEST_DIR, 'input_clean.wav');

  // Pure high-SNR sine tone
  execSync(
    `ffmpeg -y -f lavfi -i "sine=frequency=440:duration=1.5" -c:a pcm_s16le "${cleanWav}"`,
    { stdio: 'pipe' }
  );

  const res = spawnSync(
    'python3',
    ['scripts/audio_restoration.py', cleanWav, TEST_DIR, 'test_clean_aud'],
    { encoding: 'utf-8' }
  );

  assert.equal(res.status, 0, `Python script failed: ${res.stderr}`);
  const data = JSON.parse(res.stdout);

  assert.equal(data.success, true);
  assert.equal(data.metrics.isCleanSignal, true, 'Clean signal must be flagged as clean');
  assert.ok(data.method_used.includes('Pristine'), 'Method should preserve pristine signal');
});

test('Video Pipeline: inpaints frames, synchronizes audio track, and exports playable MP4', () => {
  const sampleVid = path.join(TEST_DIR, 'input_video.mp4');

  // Generate 1-second video with audio track
  execSync(
    `ffmpeg -y -f lavfi -i "testsrc=duration=1:size=160x120:rate=10" -f lavfi -i "sine=frequency=440:duration=1" -c:v libx264 -pix_fmt yuv420p -c:a aac "${sampleVid}"`,
    { stdio: 'pipe' }
  );

  const res = spawnSync(
    'python3',
    ['scripts/video_restoration.py', sampleVid, TEST_DIR, 'test_unit_vid'],
    { encoding: 'utf-8' }
  );

  assert.equal(res.status, 0, `Video Python script failed: ${res.stderr}`);
  const data = JSON.parse(res.stdout);

  assert.equal(data.success, true);
  assert.equal(data.has_audio_synced, true, 'Original audio track must be synchronized into reconstructed video');
  assert.ok(fs.existsSync(data.mp4_path), 'Reconstructed MP4 file must exist');
  assert.ok(fs.existsSync(data.overlay_mp4_path), 'Section C Damage Scanner overlay MP4 must exist');
  assert.ok(data.mp4_size > 1000, 'MP4 size must be non-empty');
  assert.ok(data.metrics.psnrDb > 30, 'PSNR metric must be computed');
  assert.ok(data.metrics.ssim > 0.9, 'SSIM metric must be high');
  assert.ok(data.damaged_frames_list.length > 0, 'Frame damage records must be populated');
});

test('Video Pipeline: accurately reconstructs dark-space moving object across >5 consecutive damaged frames without blur or sky false-positives', () => {
  const damagedVid = path.join(TEST_DIR, 'space_damaged.mp4');
  const rawInput = path.join(TEST_DIR, 'space_raw.rgb');
  const W = 320;
  const H = 240;
  const totalFrames = 16;
  const frameBytes = W * H * 3;
  const buf = Buffer.alloc(totalFrames * frameBytes);

  // Build synthetic space scene: dark space sky (6, 9, 16) + stars + crisp textured moving orb + telemetry grid
  for (let f = 0; f < totalFrames; f++) {
    const off = f * frameBytes;
    const cx = 60 + f * 12;
    const cy = 120;
    const radius = 28;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = off + (y * W + x) * 3;
        // Dark space sky background
        let r = 6;
        let g = 9;
        let b = 16;

        // Crisp background stars
        if (((x * 73 + y * 151) % 997) === 0) {
          r = 220; g = 230; b = 255;
        }

        // Subtle nebula band across middle
        if (y >= 80 && y <= 165) {
          r = Math.max(r, 28 + ((x >> 2) % 18));
          g = Math.max(g, 42 + ((y >> 1) % 24));
          b = Math.max(b, 78 + ((x + y) % 25));
        }

        // Crisp moving spacecraft / planet orb
        const dx = x - cx;
        const dy = y - cy;
        const dist2 = dx * dx + dy * dy;
        if (dist2 <= radius * radius) {
          const checker = ((Math.floor(dx / 4) + Math.floor(dy / 4)) & 1) === 0;
          r = checker ? 235 : 150;
          g = checker ? 185 : 105;
          b = checker ? 110 : 75;
        }

        // Inject black sensor dropout block across 6 consecutive frames (frames 3..8) covering x:100..180, y:90..155
        if (f >= 3 && f <= 8 && x >= 100 && x < 180 && y >= 90 && y < 155) {
          r = 0; g = 0; b = 0;
        }

        // Inject white cosmic ray streak on frame 10
        if (f === 10 && x >= 50 && x < 260 && y >= 50 && y < 56) {
          r = 255; g = 255; b = 255;
        }

        buf[idx] = r;
        buf[idx + 1] = g;
        buf[idx + 2] = b;
      }
    }
  }

  fs.writeFileSync(rawInput, buf);
  execSync(
    `ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s ${W}x${H} -r 10 -i "${rawInput}" -f lavfi -i "sine=frequency=520:duration=1.6" -c:v libx264 -pix_fmt yuv420p -crf 10 -c:a aac -shortest "${damagedVid}"`,
    { stdio: 'pipe' }
  );

  const res = spawnSync(
    'python3',
    ['scripts/video_restoration.py', damagedVid, TEST_DIR, 'test_space_vid'],
    { encoding: 'utf-8' }
  );

  assert.equal(res.status, 0, `Space video script failed: ${res.stderr}`);
  const data = JSON.parse(res.stdout);

  assert.equal(data.success, true);
  assert.equal(data.width, W, 'Resolution width should be preserved');
  assert.equal(data.height, H, 'Resolution height should be preserved');
  assert.equal(data.has_audio_synced, true);
  assert.ok(fs.existsSync(data.mp4_path));
  assert.ok(fs.existsSync(data.overlay_mp4_path));

  // Verify clean dark-sky frames (e.g. frames 0, 1, 2, 12, 13, 14) were NOT falsely flagged as damaged
  const flaggedSet = new Set(
    data.damaged_frames_list.filter((f: { hasDamage: boolean }) => f.hasDamage).map((f: { frameIndex: number }) => f.frameIndex)
  );
  for (const cleanIdx of [0, 1, 2, 12, 13, 14]) {
    assert.equal(flaggedSet.has(cleanIdx), false, `Clean dark-space frame ${cleanIdx} must not be falsely flagged as damaged`);
  }
  for (const dmgIdx of [3, 4, 5, 6, 7, 8, 10]) {
    assert.equal(flaggedSet.has(dmgIdx), true, `Damaged frame ${dmgIdx} must be detected`);
  }

  // Verify PNG thumbnails exist on disk and are PNGs (not blurry small JPEGs)
  const thumbsDir = path.join(TEST_DIR, 'test_space_vid_thumbs');
  const firstRecThumb = path.basename(data.damaged_frames_list[0].reconstructedThumbnailUrl);
  assert.ok(firstRecThumb.endsWith('.png'), 'Thumbnails must be lossless PNG');
  assert.ok(fs.existsSync(path.join(thumbsDir, firstRecThumb)), 'Thumbnail file must exist on disk');

  // Decode reconstructed MP4 back to raw RGB and inspect frame 5 inside the repaired region (x:115..165, y:100..145)
  const decodedRecRaw = path.join(TEST_DIR, 'space_decoded_rec.rgb');
  execSync(
    `ffmpeg -y -v error -i "${data.mp4_path}" -f rawvideo -pix_fmt rgb24 "${decodedRecRaw}"`,
    { stdio: 'pipe' }
  );
  const recBuf = fs.readFileSync(decodedRecRaw);
  const f5Off = 5 * frameBytes;
  let blackHolePixels = 0;
  let sampleCount = 0;
  let lumSum = 0;
  let lumSqSum = 0;

  for (let y = 100; y < 145; y++) {
    for (let x = 115; x < 165; x++) {
      const idx = f5Off + (y * W + x) * 3;
      const lum = (recBuf[idx] + recBuf[idx + 1] + recBuf[idx + 2]) / 3;
      if (lum < 10) blackHolePixels++;
      lumSum += lum;
      lumSqSum += lum * lum;
      sampleCount++;
    }
  }

  // Compute ground-truth background variance at same coordinates on clean frame 0 (where orb is at x=60, outside 115..165)
  const f0Off = 0;
  let gtLumSum = 0;
  let gtLumSqSum = 0;
  for (let y = 100; y < 145; y++) {
    for (let x = 115; x < 165; x++) {
      const idx = f0Off + (y * W + x) * 3;
      const lum = (buf[idx] + buf[idx + 1] + buf[idx + 2]) / 3;
      gtLumSum += lum;
      gtLumSqSum += lum * lum;
    }
  }
  const gtMeanLum = gtLumSum / sampleCount;
  const gtVariance = (gtLumSqSum / sampleCount) - (gtMeanLum * gtMeanLum);

  const meanLum = lumSum / sampleCount;
  const variance = (lumSqSum / sampleCount) - (meanLum * meanLum);
  assert.equal(blackHolePixels, 0, 'Reconstructed frame 5 dropout region must contain zero residual black pixels');
  assert.ok(meanLum > 35, `Reconstructed region must contain restored nebula texture (meanLum=${meanLum.toFixed(1)})`);
  assert.ok(
    variance >= gtVariance * 0.7,
    `Reconstructed region must preserve crisp ground-truth texture variance (actual=${variance.toFixed(1)}, groundTruth=${gtVariance.toFixed(1)})`
  );

  // Also verify undamaged crisp orb on frame 12 (cx = 204, cy = 120) is preserved without blurring
  const f12Off = 12 * frameBytes;
  let maxOrbDiff = 0;
  let orbCount = 0;
  let orbMeanDiff = 0;
  for (let y = 100; y < 140; y++) {
    for (let x = 184; x < 224; x++) {
      const idx = f12Off + (y * W + x) * 3;
      const d = Math.abs(recBuf[idx] - buf[idx]) + Math.abs(recBuf[idx + 1] - buf[idx + 1]) + Math.abs(recBuf[idx + 2] - buf[idx + 2]);
      maxOrbDiff = Math.max(maxOrbDiff, d / 3);
      orbMeanDiff += d / 3;
      orbCount++;
    }
  }
  orbMeanDiff /= orbCount;
  assert.ok(orbMeanDiff < 8, `Undamaged moving orb must be preserved crisply without temporal blur (meanDiff=${orbMeanDiff.toFixed(2)})`);
});

test('Video Pipeline: recovers persistent 120x100 black dropout across ALL frames with crisp texture (no blur smudge)', () => {
  const persVid = path.join(TEST_DIR, 'space_persistent.mp4');
  const rawInput = path.join(TEST_DIR, 'space_persistent.rgb');
  const W = 512;
  const H = 384;
  const totalFrames = 10;
  const frameBytes = W * H * 3;
  const buf = Buffer.alloc(totalFrames * frameBytes);

  for (let f = 0; f < totalFrames; f++) {
    const off = f * frameBytes;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = off + (y * W + x) * 3;
        let r = 25 + ((x * 3 + y * 5) % 40);
        let g = 40 + ((x * 7 + y * 2) % 55);
        let b = 80 + ((x + y * 3) % 70);
        if (((x * 73 + y * 151) % 331) === 0) {
          r = 240; g = 245; b = 255;
        }
        // Persistent 120x100 black dropout box across EVERY frame
        if (x >= 180 && x < 300 && y >= 140 && y < 240) {
          r = 0; g = 0; b = 0;
        }
        buf[idx] = r;
        buf[idx + 1] = g;
        buf[idx + 2] = b;
      }
    }
  }

  fs.writeFileSync(rawInput, buf);
  execSync(
    `ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s ${W}x${H} -r 10 -i "${rawInput}" -c:v libx264 -pix_fmt yuv420p -crf 16 "${persVid}"`,
    { stdio: 'pipe' }
  );

  const res = spawnSync(
    'python3',
    ['scripts/video_restoration.py', persVid, TEST_DIR, 'test_pers_vid'],
    { encoding: 'utf-8' }
  );
  assert.equal(res.status, 0, `Persistent video script failed: ${res.stderr}`);
  const data = JSON.parse(res.stdout);
  assert.equal(data.success, true);

  const decodedRecRaw = path.join(TEST_DIR, 'pers_decoded_rec.rgb');
  execSync(
    `ffmpeg -y -v error -i "${data.mp4_path}" -f rawvideo -pix_fmt rgb24 "${decodedRecRaw}"`,
    { stdio: 'pipe' }
  );
  const recBuf = fs.readFileSync(decodedRecRaw);
  const f3Off = 3 * frameBytes;
  let lumSum = 0;
  let lumSqSum = 0;
  let gradSum = 0;
  let blackPx = 0;
  let count = 0;

  // Inspect deep interior (x: 215..265, y: 165..215) > 35px from border
  for (let y = 165; y < 215; y++) {
    for (let x = 215; x < 265; x++) {
      const idx = f3Off + (y * W + x) * 3;
      const lum = (recBuf[idx] + recBuf[idx + 1] + recBuf[idx + 2]) / 3;
      const lumR = (recBuf[idx + 3] + recBuf[idx + 4] + recBuf[idx + 5]) / 3;
      if (lum < 15) blackPx++;
      lumSum += lum;
      lumSqSum += lum * lum;
      gradSum += Math.abs(lum - lumR);
      count++;
    }
  }
  const meanLum = lumSum / count;
  const variance = (lumSqSum / count) - (meanLum * meanLum);
  const avgGrad = gradSum / count;

  assert.equal(blackPx, 0, 'Persistent hole deep center must contain zero black pixels');
  assert.ok(meanLum > 55, `Persistent hole center must be bright visible scene (meanLum=${meanLum.toFixed(1)})`);
  assert.ok(variance > 120, `Persistent hole center must preserve crisp detail variance (variance=${variance.toFixed(1)})`);
  assert.ok(avgGrad > 6, `Persistent hole center must have sharp texture gradients instead of blur (avgGrad=${avgGrad.toFixed(2)})`);
});


