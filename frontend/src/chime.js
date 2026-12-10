// A short chime when it is time to take a photo (a check-in is due, the session is over, or the
// self-timer is about to fire). Made with Web Audio, so there is no sound file to load.
// Phones only let a page play sound after a tap, so unlockAudio() runs on the first button tap.

let ctx = null;

function context() {
  if (ctx) return ctx;
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return null;
  ctx = new AC();
  return ctx;
}

export function unlockAudio() {
  const c = context();
  if (!c) return;
  if (c.state === "suspended") c.resume().catch(() => {});
  // A silent blip: iOS Safari needs a sound started inside the tap to allow later ones.
  const g = c.createGain();
  g.gain.value = 0;
  g.connect(c.destination);
  const o = c.createOscillator();
  o.connect(g);
  o.start();
  o.stop(c.currentTime + 0.01);
}

function tone(c, freq, start, length, volume) {
  const o = c.createOscillator();
  const g = c.createGain();
  o.type = "sine";
  o.frequency.value = freq;
  g.gain.setValueAtTime(0.0001, start);
  g.gain.exponentialRampToValueAtTime(volume, start + 0.02);
  g.gain.exponentialRampToValueAtTime(0.0001, start + length);
  o.connect(g);
  g.connect(c.destination);
  o.start(start);
  o.stop(start + length + 0.05);
}

// Three rising notes, plus a buzz on phones that support vibration (not iPhone).
export function chime() {
  try {
    const c = context();
    if (c) {
      if (c.state === "suspended") c.resume().catch(() => {});
      const t = c.currentTime + 0.02;
      tone(c, 660, t, 0.35, 0.3);
      tone(c, 880, t + 0.18, 0.35, 0.3);
      tone(c, 1320, t + 0.36, 0.6, 0.3);
    }
    if (navigator.vibrate) navigator.vibrate([200, 100, 200]);
  } catch (e) {
    // sound is a convenience; never let it break the capture flow
  }
}

// One short beep, for the self-timer countdown.
export function tick(last = false) {
  try {
    const c = context();
    if (!c) return;
    if (c.state === "suspended") c.resume().catch(() => {});
    tone(c, last ? 1320 : 880, c.currentTime + 0.01, last ? 0.25 : 0.12, 0.25);
  } catch (e) {
    // ignore
  }
}
