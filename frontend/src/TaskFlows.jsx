import { useCallback, useEffect, useRef, useState } from "react";
import CameraCapture from "./CameraCapture.jsx";
import { chime } from "./chime.js";
import {
  addCheckin,
  getTask,
  postLatencyReport,
  requestChallenge,
  requestViewChallenge,
  startSession,
  submitTaskWithWager,
  timedSubmit,
} from "./api.js";

// Screens for the two hard-to-capture task types (Checkpoint 5). Until Checkpoint 4 they existed
// only as API endpoints and were photographed with the camera app and a stopwatch. Here every
// angle and every check-in time comes from the server, and each submission posts a latency report
// from the phone, like the single-scene flow.

function report(label, timings, verdictMs, response) {
  if (!timings.length) return;
  postLatencyReport({
    label,
    checks_ms: Math.max(...timings.map((x) => x.checks_ms)),
    upload_ms: timings.filter((x) => x.role !== "checkin").reduce((s, x) => s + x.upload_ms, 0),
    upload_photo_max_ms: Math.max(...timings.filter((x) => x.role !== "checkin").map((x) => x.upload_ms), 0),
    photos: timings.filter((x) => x.role !== "checkin").length,
    verdict_ms: verdictMs,
    server_s: response.server_s,
    photo_bytes: timings.reduce((s, x) => s + x.photo_bytes, 0),
  }).catch(() => {}); // a failed report never blocks the result
}

async function submitTimed(label, task, userId, beforeIds, afterIds, timings) {
  const { response, verdictMs } = await timedSubmit(() =>
    submitTaskWithWager({ taskId: task.id, userId, beforeCaptureIds: beforeIds, afterCaptureIds: afterIds })
  );
  report(label, timings, verdictMs, response);
  return response;
}

// --- multi-view: before from every assigned angle, do the task, after from every angle ------

function ViewCapture({ userId, task, role, index, onCaptured, onTimings }) {
  const fetchChallenge = useCallback(
    () => requestViewChallenge(userId, role, task.id, index),
    [userId, role, task.id, index]
  );
  return (
    <CameraCapture
      userId={userId}
      role={role}
      fetchChallenge={fetchChallenge}
      title={`${role === "before" ? "Before" : "After"}, angle ${index + 1} of ${task.view_prompts.length}: ${task.view_prompts[index]}`}
      onCaptured={onCaptured}
      onTimings={onTimings}
    />
  );
}

export function MultiViewFlow({ userId, task, onDone }) {
  const n = task.view_prompts.length;
  const [phase, setPhase] = useState("before"); // before -> doing -> after -> verifying
  const [index, setIndex] = useState(0);
  const befores = useRef([]);
  const afters = useRef([]);
  const timings = useRef([]);

  async function captured(id) {
    const list = phase === "before" ? befores.current : afters.current;
    list[index] = id;
    if (index + 1 < n) return setIndex(index + 1);
    if (phase === "before") {
      setIndex(0);
      return setPhase("doing");
    }
    setPhase("verifying");
    try {
      onDone(await submitTimed("multi_view", task, userId, befores.current, afters.current, timings.current), null);
    } catch (e) {
      onDone(null, e.message);
    }
  }

  if (phase === "doing") {
    return (
      <section>
        <h2>Now do the task</h2>
        <p>Task: {task.description}. Do it now, then take one after photo from each of the {n} angles.</p>
        <button onClick={() => setPhase("after")}>I'm done, take the after photos</button>
      </section>
    );
  }
  if (phase === "verifying") return <p className="spinner">Checking all {n} angles...</p>;
  return (
    <ViewCapture
      key={`${phase}-${index}`}
      userId={userId}
      task={task}
      role={phase}
      index={index}
      onCaptured={captured}
      onTimings={(t) => timings.current.push(t)}
    />
  );
}

// --- time-spread: before, start the clock, check-ins when the server says, after --------------

function clock(s) {
  const v = Math.max(0, Math.round(s));
  return `${Math.floor(v / 60)}:${String(v % 60).padStart(2, "0")}`;
}

export function TimeSpreadFlow({ userId, task: initial, onDone }) {
  const [task, setTask] = useState(initial);
  const [phase, setPhase] = useState("before"); // before -> running -> checkin -> running ... -> after -> verifying
  const [beforeId, setBeforeId] = useState(null);
  const [startedAt, setStartedAt] = useState(null); // performance.now() when the session started
  const [elapsed, setElapsed] = useState(0);
  const [notice, setNotice] = useState("");
  const [retryAt, setRetryAt] = useState(null);
  const timings = useRef([]);

  const refresh = useCallback(async () => {
    const t = await getTask(task.id, userId);
    setTask(t);
    return t;
  }, [task.id, userId]);

  // While the session runs, ask the server every 2 s whether a check-in is due. The schedule
  // itself is never sent to the browser, so the prompt cannot be anticipated.
  useEffect(() => {
    if (phase !== "running") return undefined;
    const timer = setInterval(async () => {
      setElapsed((performance.now() - startedAt) / 1000);
      try {
        const t = await refresh();
        if (t.checkin_due !== null && t.checkin_due !== undefined) {
          setNotice("");
          setPhase("checkin");
        } else if ((performance.now() - startedAt) / 1000 >= t.session_s + 1) {
          setPhase("after");
        }
      } catch (e) {
        setNotice(e.message);
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [phase, startedAt, refresh]);

  const checkinChallenge = useCallback(() => requestChallenge(userId, "checkin"), [userId]);

  async function begin(id) {
    setBeforeId(id);
    try {
      const t = await startSession(task.id, userId);
      setTask(t);
      setStartedAt(performance.now());
      setPhase("running");
    } catch (e) {
      onDone(null, e.message);
    }
  }

  async function checkedIn(captureId) {
    const r = await addCheckin(task.id, userId, captureId).catch((e) => ({ ok: false, reason: e.message }));
    if (r.ok) {
      setNotice(`Check-in ${r.index + 1} of ${task.n_checkins} accepted.`);
      setRetryAt(null);
    } else if (r.retry_in_s) {
      // Taken too early: the next window opens in retry_in_s. Wait, then the prompt comes back.
      setRetryAt(performance.now() + r.retry_in_s * 1000);
      setNotice(`Too early for that check-in. The next one opens in about ${Math.round(r.retry_in_s)} s.`);
    } else {
      setNotice(`That check-in was not counted (${r.reason}).`);
    }
    setPhase("running");
  }

  async function finish(afterId) {
    setPhase("verifying");
    try {
      onDone(await submitTimed("time_spread", task, userId, [beforeId], [afterId], timings.current), null);
    } catch (e) {
      onDone(null, e.message);
    }
  }

  // Chime when it is time to take a photo: a check-in is due, or the session is over.
  const lastPhase = useRef(phase);
  useEffect(() => {
    if (lastPhase.current === "running" && (phase === "checkin" || phase === "after")) chime();
    lastPhase.current = phase;
  }, [phase]);

  const onTimings = (t) => timings.current.push(t);
  if (phase === "before") {
    return (
      <>
        <p className="banner">Session: {task.description}, {clock(task.session_s)} long, with {task.n_checkins} surprise check-ins.
          Take the before photo, and the clock starts.</p>
        <CameraCapture key="before" userId={userId} role="before" onCaptured={begin} onTimings={onTimings} />
      </>
    );
  }
  if (phase === "checkin") {
    return (
      <>
        <p className="banner">Check-in due now. Photograph yourself at the activity within 2 minutes.</p>
        <CameraCapture key={`checkin-${elapsed}`} userId={userId} role="checkin" title="Check-in photo"
          fetchChallenge={checkinChallenge} onCaptured={checkedIn} onTimings={onTimings} />
      </>
    );
  }
  if (phase === "after") {
    return (
      <>
        <p className="banner">The session is over. Take the after photo.</p>
        <CameraCapture key="after" userId={userId} role="after" onCaptured={finish} onTimings={onTimings} />
      </>
    );
  }
  if (phase === "verifying") return <p className="spinner">Checking the session...</p>;
  return (
    <section>
      <h2>Session running</h2>
      <p className="clock">{clock(elapsed)} <span className="muted">of {clock(task.session_s)}</span></p>
      <p>Keep this page open with the sound on. When a check-in is due, the phone chimes and the camera opens by itself.</p>
      <p>Check-ins done: {task.checkins_done.length} of {task.n_checkins}</p>
      {notice && <p className="notice">{notice}</p>}
      {retryAt && <p className="muted">Next window in about {Math.max(0, Math.round((retryAt - performance.now()) / 1000))} s.</p>}
    </section>
  );
}
