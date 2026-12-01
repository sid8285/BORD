// Camera-only capture helpers. There is deliberately no <input type="file"> anywhere in the app:
// a photo can only come from a live getUserMedia stream drawn onto a canvas.

// `facing` is "environment" (back camera, the default) or "user" (front camera, for photographing
// yourself at a time-spread check-in).
export async function openCamera(facing = "environment") {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("This browser cannot open the camera (needs https or localhost).");
  }
  return navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1440 } },
    audio: false,
  });
}

export function stopCamera(stream) {
  if (stream) stream.getTracks().forEach((track) => track.stop());
}

// Must match CODE_ALPHABET in backend/bord/challenge.py (a backend test checks this line).
export const CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";

// The same code as a strip of black and white cells under the text, which the server reads
// back from the uploaded photo (backend/bord/stamp.py documents the layout; keep them in step).
// Cells: 1 0 | 5 bits per character, most significant first | 0 1.
export function stampCells(code) {
  const bits = [];
  for (const ch of code.toUpperCase()) {
    const index = CODE_ALPHABET.indexOf(ch);
    if (index < 0) throw new Error(`Code character ${ch} is not in the alphabet.`);
    for (let shift = 4; shift >= 0; shift -= 1) bits.push((index >> shift) & 1);
  }
  return [1, 0, ...bits, 0, 1];
}

export function drawStampStrip(ctx, width, code) {
  const pad = Math.round(width * 0.02);
  const size = Math.round(width * 0.06);
  const cell = Math.max(4, Math.round(width * 0.012));
  const x0 = pad;
  const y0 = 2 * pad + size + 2 * pad;
  ctx.save();
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(x0, y0, 36 * cell, 4 * cell);
  ctx.fillStyle = "#000000";
  stampCells(code).forEach((bit, i) => {
    if (bit) ctx.fillRect(x0 + cell + i * cell, y0 + cell, cell, 2 * cell);
  });
  ctx.restore();
}

// Draw the challenge code into the pixels of the captured frame, so the code travels with the
// photo and a photo taken before the challenge was issued cannot show it.
export function drawChallengeOverlay(ctx, width, height, challenge) {
  const pad = Math.round(width * 0.02);
  const size = Math.round(width * 0.06);
  ctx.save();
  ctx.font = `bold ${size}px ui-monospace, Menlo, monospace`;
  ctx.textBaseline = "top";
  const text = challenge.code;
  const boxWidth = ctx.measureText(text).width + pad * 2;
  const boxHeight = size + pad * 2;
  ctx.fillStyle = "rgba(0, 0, 0, 0.75)";
  ctx.fillRect(pad, pad, boxWidth, boxHeight);
  ctx.fillStyle = "#ffffff";
  ctx.fillText(text, pad * 2, pad * 2);
  ctx.restore();
  drawStampStrip(ctx, width, challenge.code);
}

// Checkpoint 6: the long side of the uploaded photo. The server sends at most 1024 px to the model,
// so a full 1920 px frame only made the upload ~3.5x larger (upload p95 4.0 s at Checkpoint 5). The
// challenge code, stamp strip and frame hash are all drawn on and computed from this smaller frame.
export const UPLOAD_MAX_SIDE = 1024;

// Grab the current video frame as a JPEG blob. canvas.toBlob drops all EXIF (Assumption 3).
export function grabFrame(video, challenge, maxSide = UPLOAD_MAX_SIDE) {
  const srcWidth = video.videoWidth;
  const srcHeight = video.videoHeight;
  if (!srcWidth || !srcHeight) throw new Error("The camera is not ready yet.");
  const scale = Math.min(1, maxSide / Math.max(srcWidth, srcHeight));
  const width = Math.round(srcWidth * scale);
  const height = Math.round(srcHeight * scale);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(video, 0, 0, width, height);
  if (challenge) drawChallengeOverlay(ctx, width, height, challenge);
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve({ blob, width, height }) : reject(new Error("Could not encode the frame."))),
      "image/jpeg",
      0.9
    );
  });
}

// --- Checkpoint 5: the in-browser capture checks (real-time stage 1, budget 1000 ms) ---

export const CHECKS_BUDGET_MS = 1000;

// Area-average ("box") resize of a grayscale image, the same filter as PIL's Image.Resampling.BOX:
// each output pixel is the mean of the source area it covers, with fractional edge weights.
function boxResize(src, sw, sh, dw, dh) {
  const out = new Float64Array(dw * dh);
  const sx = sw / dw;
  const sy = sh / dh;
  for (let oy = 0; oy < dh; oy += 1) {
    const y0 = oy * sy;
    const y1 = y0 + sy;
    for (let ox = 0; ox < dw; ox += 1) {
      const x0 = ox * sx;
      const x1 = x0 + sx;
      let sum = 0;
      let area = 0;
      for (let y = Math.floor(y0); y < Math.ceil(y1); y += 1) {
        const wy = Math.min(y + 1, y1) - Math.max(y, y0);
        for (let x = Math.floor(x0); x < Math.ceil(x1); x += 1) {
          const w = wy * (Math.min(x + 1, x1) - Math.max(x, x0));
          sum += w * src[y * sw + x];
          area += w;
        }
      }
      out[oy * dw + ox] = sum / area;
    }
  }
  return out;
}

// 64-bit difference hash of a canvas, computed the way backend/bord/imaging.py does it: grayscale
// (ITU-R 601 weights, PIL mode L), box-averaged to 64x64, box-averaged again to 9x8, then one bit per
// "left pixel brighter than its right neighbour", row-major, as 16 hex characters. The server
// recomputes it from the bytes it receives (bord.browser_checks).
//
// Checkpoint 5 fix: the course branch let canvas drawImage shrink the frame straight to 9x8. Safari
// samples only a few source pixels for such a large reduction, so on a 1440x1920 iPhone frame the
// two hashes of one photo differed by 16 to 22 bits, over the 12-bit limit, and every honest phone
// capture was flagged.
export function frameHash(canvas) {
  const { width, height } = canvas;
  const { data } = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, width, height);
  const gray = new Float64Array(width * height);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 1) {
    gray[j] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
  }
  const g64 = boxResize(gray, width, height, 64, 64).map(Math.round);
  const g = boxResize(g64, 64, 64, 9, 8).map(Math.round);
  let hex = "";
  let nibble = 0;
  let count = 0;
  for (let row = 0; row < 8; row += 1) {
    for (let col = 0; col < 8; col += 1) {
      nibble = (nibble << 1) | (g[row * 9 + col] > g[row * 9 + col + 1] ? 1 : 0);
      count += 1;
      if (count % 4 === 0) {
        hex += nibble.toString(16);
        nibble = 0;
      }
    }
  }
  return hex;
}

function tinyFrame(video) {
  const canvas = document.createElement("canvas");
  canvas.width = 32;
  canvas.height = 24;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(video, 0, 0, 32, 24);
  return ctx.getImageData(0, 0, 32, 24).data;
}

// Liveness: the mean absolute luminance change between two frames of the live stream taken
// ~120 ms apart. A real camera shows sensor noise and hand motion; a stream replaying one still
// image gives exactly 0. The server flags a score below 0.3 (bord.browser_checks.LIVENESS_MIN).
export async function livenessScore(video, gapMs = 120) {
  const a = tinyFrame(video);
  await new Promise((resolve) => setTimeout(resolve, gapMs));
  const b = tinyFrame(video);
  let sum = 0;
  for (let i = 0; i < a.length; i += 4) {
    sum += Math.abs(a[i] * 0.299 + a[i + 1] * 0.587 + a[i + 2] * 0.114 - (b[i] * 0.299 + b[i + 1] * 0.587 + b[i + 2] * 0.114));
  }
  return sum / (a.length / 4);
}

// Run both checks under one timer and report how long they took, so the 1 s stage budget is
// measured on the phone and not assumed. Returns {frameHash, liveness, checksMs}.
export async function runCaptureChecks(video, frameBlob) {
  const t0 = performance.now();
  const liveness = await livenessScore(video);
  const bitmap = await createImageBitmap(frameBlob);
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  canvas.getContext("2d").drawImage(bitmap, 0, 0);
  const hash = frameHash(canvas);
  return { frameHash: hash, liveness, checksMs: performance.now() - t0 };
}
