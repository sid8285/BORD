import { useCallback, useEffect, useRef, useState } from "react";
import { requestChallenge, uploadCapture } from "./api.js";
import { tick } from "./chime.js";
import { CHECKS_BUDGET_MS, grabFrame, openCamera, runCaptureChecks, stopCamera } from "./camera.js";

// One capture step ("before" or "after"). Shows the live camera and the challenge the server
// issued; on Capture it draws the code into the frame and uploads it at once, so the server's
// receive time is the capture time. The challenge lifetime is counted down locally from the
// moment it arrived (relative time only; the server decides whether it is still valid).
// `fetchChallenge` (optional) replaces the plain challenge request, e.g. a multi-view angle; `title`
// overrides the heading. Both default to the single-scene flow.
export default function CameraCapture({ userId, role, onCaptured, onTimings, fetchChallenge, title }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [challenge, setChallenge] = useState(null);
  const [secondsLeft, setSecondsLeft] = useState(0);
  const [status, setStatus] = useState("starting");
  const [error, setError] = useState("");
  // Checkpoint 5, from collecting on a phone: switch to the front camera, and a self-timer so the
  // phone can be propped up for a check-in that has to show the person at the activity.
  const [facing, setFacing] = useState(role === "checkin" ? "user" : "environment");
  const [timerS, setTimerS] = useState(0);
  const [countdown, setCountdown] = useState(0);

  const newChallenge = useCallback(async () => {
    const c = fetchChallenge ? await fetchChallenge() : await requestChallenge(userId, role);
    setChallenge(c);
    setSecondsLeft(Math.round(c.expires_at - c.issued_at));
    return c;
  }, [userId, role, fetchChallenge]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        setStatus("starting");
        const stream = await openCamera(facing);
        if (cancelled) return stopCamera(stream);
        streamRef.current = stream;
        videoRef.current.srcObject = stream;
        // Enable Capture only once frames arrive, or the first tap can hit an empty video.
        await new Promise((resolve) => {
          const v = videoRef.current;
          if (v.readyState >= 2) return resolve();
          v.addEventListener("loadeddata", resolve, { once: true });
          setTimeout(resolve, 3000);
        });
        if (cancelled) return undefined;
        await newChallenge();
        setStatus("ready");
      } catch (e) {
        setError(e.message);
        setStatus("error");
      }
    })();
    return () => {
      cancelled = true;
      stopCamera(streamRef.current);
    };
  }, [newChallenge, facing]);

  useEffect(() => {
    if (status !== "ready") return undefined;
    const timer = setInterval(() => setSecondsLeft((s) => Math.max(0, s - 1)), 1000);
    return () => clearInterval(timer);
  }, [status, challenge]);

  async function startCapture() {
    if (!timerS) return capture();
    setStatus("countdown");
    for (let s = timerS; s > 0; s -= 1) {
      setCountdown(s);
      if (s <= 3) tick(s === 1);
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    setCountdown(0);
    return capture();
  }

  async function capture() {
    setStatus("uploading");
    setError("");
    try {
      const { blob } = await grabFrame(videoRef.current, challenge);
      const checks = await runCaptureChecks(videoRef.current, blob);
      if (checks.checksMs > CHECKS_BUDGET_MS) {
        // Over the 1 s stage budget: still upload (the server decides), but say so in the report.
        console.warn(`capture checks took ${Math.round(checks.checksMs)} ms, over ${CHECKS_BUDGET_MS} ms`);
      }
      const result = await uploadCapture({ userId, role, challenge, blob, checks });
      if (onTimings) onTimings({ role, checks_ms: checks.checksMs, upload_ms: result.upload_ms, photo_bytes: result.photo_bytes });
      if (!result.challenge_ok) {
        // Expired or already used: get a fresh code and let the user retake.
        setError(`The server rejected that capture (${result.reason}). Take it again.`);
        await newChallenge();
        setStatus("ready");
        return;
      }
      onCaptured(result.capture_id);
    } catch (e) {
      setError(e.message);
      setStatus("ready");
    }
  }

  return (
    <section className="capture">
      <h2>{title || (role === "before" ? "Before photo" : role === "checkin" ? "Check-in photo" : "After photo")}</h2>
      <video ref={videoRef} autoPlay playsInline muted />
      {challenge && (
        <p className="challenge">
          Code <strong className="code">{challenge.code}</strong> will be stamped on the photo.
          {challenge.angle && <> Hold the camera <strong>{challenge.angle}</strong>.</>} Valid for {secondsLeft}s.
        </p>
      )}
      {error && <p className="error">{error}</p>}
      <div className="controls">
        <button type="button" className="secondary" disabled={status === "uploading" || status === "countdown"}
          onClick={() => setFacing((f) => (f === "user" ? "environment" : "user"))}>
          {facing === "user" ? "Use back camera" : "Use front camera"}
        </button>
        <label>
          Timer
          <select value={timerS} onChange={(e) => setTimerS(parseInt(e.target.value, 10))}
            disabled={status === "countdown"}>
            <option value={0}>Off</option>
            <option value={3}>3 s</option>
            <option value={10}>10 s</option>
          </select>
        </label>
      </div>
      <button onClick={startCapture} disabled={status !== "ready" || secondsLeft === 0}>
        {status === "uploading" ? "Uploading..." : status === "countdown" ? `Taking photo in ${countdown}...` : "Capture"}
      </button>
      {secondsLeft === 0 && status === "ready" && (
        <button className="secondary" onClick={newChallenge}>Get a new code</button>
      )}
    </section>
  );
}
