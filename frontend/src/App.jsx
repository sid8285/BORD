import { useRef, useState } from "react";
import CameraCapture from "./CameraCapture.jsx";
import DeviceTest from "./DeviceTest.jsx";
import { MultiViewFlow, TimeSpreadFlow } from "./TaskFlows.jsx";
import { createTask, postLatencyReport, submitTaskWithWager, timedSubmit } from "./api.js";

const USER_KEY = "bord-user-id";

// A stand-in for sign-in until Checkpoint 4 adds accounts: a random id kept in this browser.
function localUserId() {
  let id = null;
  try {
    id = localStorage.getItem(USER_KEY);
  } catch (e) {
    id = null;
  }
  if (!id) {
    id = "u" + Math.random().toString(36).slice(2, 10);
    try {
      localStorage.setItem(USER_KEY, id);
    } catch (e) {
      // private mode: the id lasts for this page load only
    }
  }
  return id;
}

export default function App() {
  const [userId] = useState(localUserId);
  const [task, setTask] = useState("");
  const [wager, setWager] = useState("5.00"); // dollars, Stripe test mode: no real money moves
  const [hours, setHours] = useState("1");    // deadline, hours from now (server clock decides)
  const [taskId, setTaskId] = useState(null);
  const [taskType, setTaskType] = useState("single_scene");
  const [nViews, setNViews] = useState("2");
  const [sessionMin, setSessionMin] = useState("5");
  const [nCheckins, setNCheckins] = useState("2");
  const [created, setCreated] = useState(null); // the task as the server returned it
  const [step, setStep] = useState("task"); // task -> before -> after -> verifying -> result
  const [beforeId, setBeforeId] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const timings = useRef([]); // per-photo browser timings, reported with the verdict time

  if (new URLSearchParams(window.location.search).has("device-test")) return <DeviceTest />;

  async function finish(afterId) {
    setStep("verifying");
    setError("");
    try {
      // Time the verdict as the person waits for it: tap on submit to the decision on screen.
      const { response, verdictMs } = await timedSubmit(() =>
        submitTaskWithWager({
          taskId,
          userId,
          beforeCaptureIds: [beforeId],
          afterCaptureIds: [afterId],
        })
      );
      setResult(response);
      const t = timings.current;
      postLatencyReport({
        label: "single_scene",
        checks_ms: Math.max(...t.map((x) => x.checks_ms)),
        upload_ms: t.reduce((sum, x) => sum + x.upload_ms, 0),  // both photos
        upload_photo_max_ms: Math.max(...t.map((x) => x.upload_ms)),
        photos: t.length,
        verdict_ms: verdictMs,
        server_s: response.server_s,
        photo_bytes: t.reduce((sum, x) => sum + x.photo_bytes, 0),
      }).catch(() => {});  // a failed report never blocks the result
      timings.current = [];
      setStep("result");
    } catch (e) {
      setError(e.message);
      setStep("result");
    }
  }

  return (
    <main>
      <header>
        <h1>BORD</h1>
        <p className="muted">Bet on it, prove it with a photo. Test mode: no real money moves.</p>
      </header>
      {step === "task" && (
        <section>
          <label>
            What will you do?
            <input value={task} onChange={(e) => setTask(e.target.value)} placeholder="Put the dishes away" />
          </label>
          <label>
            Task type
            <select value={taskType} onChange={(e) => setTaskType(e.target.value)}>
              <option value="single_scene">One photo before and after</option>
              <option value="multi_view">Several angles</option>
              <option value="time_spread">Timed session with check-ins</option>
            </select>
          </label>
          {taskType === "multi_view" && (
            <label>
              Angles (2 to 4)
              <input value={nViews} onChange={(e) => setNViews(e.target.value)} inputMode="numeric" />
            </label>
          )}
          {taskType === "time_spread" && (
            <div className="row">
              <label>
                Length (minutes)
                <input value={sessionMin} onChange={(e) => setSessionMin(e.target.value)} inputMode="decimal" />
              </label>
              <label>
                Check-ins
                <input value={nCheckins} onChange={(e) => setNCheckins(e.target.value)} inputMode="numeric" />
              </label>
            </div>
          )}
          <div className="row">
          <label>
            Wager (USD)
            <input value={wager} onChange={(e) => setWager(e.target.value)} inputMode="decimal" />
          </label>
          <label>
            Deadline (hours)
            <input value={hours} onChange={(e) => setHours(e.target.value)} inputMode="decimal" />
          </label>
          </div>
          {error && <p className="error">{error}</p>}
          <button
            disabled={!task.trim() || !(parseFloat(wager) >= 0.5) || !(parseFloat(hours) > 0)}
            onClick={async () => {
              setError("");
              try {
                // The server places the Stripe hold before the first photo is taken.
                const made = await createTask({
                  userId,
                  description: task,
                  taskType,
                  wagerCents: Math.round(parseFloat(wager) * 100),
                  deadlineS: parseFloat(hours) * 3600,
                  nViews: taskType === "multi_view" ? parseInt(nViews, 10) : 0,
                  sessionS: taskType === "time_spread" ? parseFloat(sessionMin) * 60 : 0,
                  nCheckins: taskType === "time_spread" ? parseInt(nCheckins, 10) : 0,
                });
                setTaskId(made.task.id);
                setCreated(made.task);
                setStep(taskType === "single_scene" ? "before" : "flow");
              } catch (e) {
                setError(e.message);
              }
            }}
          >
            Hold the wager and take the before photo
          </button>
        </section>
      )}
      {step === "before" && (
        <CameraCapture
          key="before"
          userId={userId}
          role="before"
          onTimings={(t) => timings.current.push(t)}
          onCaptured={(id) => {
            setBeforeId(id);
            setStep("after");
          }}
        />
      )}
      {step === "after" && (
        <>
          <p className="banner">Task: {task}. Do it, then take the after photo.</p>
          <CameraCapture key="after" userId={userId} role="after" onCaptured={finish}
            onTimings={(t) => timings.current.push(t)} />
        </>
      )}
      {step === "flow" && created && (() => {
        const done = (response, err) => {
          setResult(response);
          setError(err || "");
          setStep("result");
        };
        return created.task_type === "multi_view"
          ? <MultiViewFlow userId={userId} task={created} onDone={done} />
          : <TimeSpreadFlow userId={userId} task={created} onDone={done} />;
      })()}
      {step === "verifying" && <p className="spinner">Checking your photos...</p>}
      {step === "result" && (
        <section className={`result ${result ? result.decision : ""}`}>
          {error && <p className="error">{error}</p>}
          {result && (
            <>
              <h2>
                {result.decision === "release" && "Verified: your wager is returned."}
                {result.decision === "forfeit" && "Not verified: the wager goes to charity."}
                {result.decision === "hold" && "On hold: a person will review your photos."}
                {result.decision === "request_more" && "Not sure yet: no money moved. Take the photos again."}
              </h2>
              <p>{result.reason}</p>
              {result.pairs.some((p) => p.flagged_by.length > 0) && (
                <p>Flagged by: {[...new Set(result.pairs.flatMap((p) => p.flagged_by))].join(", ")}</p>
              )}
              <p className="muted">
                Server time {result.server_s.toFixed(1)}s
                {result.pairs.some((p) => p.deadline_missed) ? " (missed the deadline)" : ""}.
              </p>
            </>
          )}
          <button
            className="secondary"
            onClick={() => {
              setTask("");
              setTaskId(null);
              setCreated(null);
              setResult(null);
              setBeforeId(null);
              setStep("task");
            }}
          >
            Start over
          </button>
        </section>
      )}
    </main>
  );
}
