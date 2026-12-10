"""FastAPI service for camera-only capture and verification (Checkpoint 3).

The flow, all on the server's clock::

    POST /api/challenges   {user_id, role}                -> code + angle prompt
    POST /api/captures     form: user_id, role, challenge_id, code, photo
                                                          -> capture_id (challenge redeemed now)
    POST /api/submissions  {user_id, task_description, before_capture_id, after_capture_id}
                                                          -> verdict and decision

The browser (frontend/src/CameraCapture.jsx) draws the challenge code onto each
captured frame and uploads it right away, so ``received_at`` is when the photo
was taken as far as the server can tell. There is no file-upload path for photos:
the only way a photo reaches ``/api/captures`` is the capture page, and the server
never trusts a client filename or timestamp. The decision is the Checkpoint 2
real-time pipeline plus the anti-cheating stage (bord.realtime, bord.anticheat).
``/api/submissions`` stops at the decision (Checkpoint 3). Checkpoint 4 adds tasks that
carry a wager held through Stripe test mode (bord.tasks, bord.payments)::

    POST /api/tasks                    {user_id, description, task_type, wager_cents, deadline_s, ...}
                                                          -> task (the hold is placed first)
    GET  /api/tasks/{id}?user_id=      -> task, with the check-in due right now (time_spread)
    POST /api/tasks/{id}/session       {user_id}          -> starts a time-spread session
    POST /api/tasks/{id}/checkins      {user_id, capture_id}
    POST /api/tasks/{id}/submit        {user_id, before_capture_ids, after_capture_ids}
                                                          -> decision, and the hold is cancelled
                                                             (release), captured (forfeit) or kept (hold)
    POST /api/tasks/sweep              -> forfeits the wagers of tasks past their deadline

Run from ``backend/``::

    uvicorn bord.api:app --port 8000
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from .anticheat import AntiCheat, AntiCheatConfig, ChallengeEvidence
from .browser_checks import browser_report
from .collect import record as collect_task
from .challenge import ROLES, ChallengeStore, Redemption
from .policy import Policy
from .dataset import Submission
from .detectors import file_metadata
from .payments import HoldError, default_holds
from .qwen_verifier import QwenVerifier
from .realtime import FORFEIT, HOLD, RELEASE, REQUEST_MORE, Budget, RealtimeVerifier
from .stamp import StampCheck, check_stamp
from .task_checks import check_multi_view, check_time_spread, combine_decisions
from .tasks import TaskError, TaskStore

MAX_PHOTO_BYTES = 15 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG"}
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


class ChallengeRequest(BaseModel):
    user_id: str
    role: str
    task_id: str | None = None      # multi_view: the task whose angle prompt this capture follows
    view_index: int | None = None   # multi_view: which of the task's angles


class TaskRequest(BaseModel):
    user_id: str
    description: str
    task_type: str = "single_scene"
    wager_cents: int
    deadline_s: float               # seconds from now, on the server clock
    n_views: int = 0                # multi_view
    session_s: float = 0.0          # time_spread
    n_checkins: int = 0             # time_spread


class UserRequest(BaseModel):
    user_id: str


class CheckinRequest(BaseModel):
    user_id: str
    capture_id: str
    retake: bool = False            # Checkpoint 5: replace this window's photo while the window is open


class TaskSubmitRequest(BaseModel):
    user_id: str
    before_capture_ids: list[str]   # one per view for multi_view (in any order), else one
    after_capture_ids: list[str]


class SubmissionRequest(BaseModel):
    user_id: str
    task_description: str
    before_capture_id: str
    after_capture_id: str


# Checkpoint 6 cuts, fixed on 2026-12-01 BEFORE the new tasks were collected, so Assumption 6 is
# judged on tasks they were not chosen on. task_scene_min: results/task_scene_20261201T040121Z;
# scene_max ("too similar to be a re-shot"): results/anticheat_20261201T035841Z. "off" disables.
TASK_SCENE_MIN = 0.35
SCENE_MAX = 0.95
CLAUDE_IMAGE_SIDE = "1024"  # long side sent to Claude for the pair verdict (Assumption 2)
SESSION_RELEASE_MIN = 0.8   # time-spread: confidence needed to return the wager
SESSION_FORFEIT_MIN = 0.8   # ... and to donate it; in between the user is asked for more evidence


def session_decision(result, flagged: bool) -> str:
    """Decision for a time-spread session from its presence verdict (prompt ``presence``).

    No verdict (timeout, refusal) is a hold. A confident "at the activity at every check-in" is a
    release unless an anti-cheating signal flagged the pairs; a confident "not at the activity" is a
    forfeit; anything less certain asks for more evidence and moves no money."""
    if result.verdict is None:
        return HOLD
    conf = result.confidence or 0.0
    if result.verdict == "completed":
        if conf >= SESSION_RELEASE_MIN:
            return HOLD if flagged else RELEASE
        return REQUEST_MORE
    return FORFEIT if conf >= SESSION_FORFEIT_MIN else REQUEST_MORE


@dataclass(frozen=True)
class Capture:
    id: str
    user_id: str
    role: str
    path: Path
    redemption: Redemption
    stamp: StampCheck
    task_id: str | None = None      # set when the challenge was issued for a multi_view angle
    view_index: int | None = None
    browser: dict | None = None     # Checkpoint 5: bord.browser_checks.browser_report of this capture


class LatencyReport(BaseModel):
    """One phone's end-to-end timing of a submission, posted by the frontend (Checkpoint 5)."""

    label: str = ""
    user_agent: str = ""
    connection: str = ""            # navigator.connection.effectiveType, e.g. "4g"
    checks_ms: float | None = None  # in-browser capture checks, budget 1000 ms
    upload_ms: float | None = None  # both photos, budget 1000 ms
    verdict_ms: float | None = None  # submit tap to decision on screen, budget 10000 ms
    server_s: float | None = None   # the server's own share, from the submit response
    photo_bytes: int | None = None
    # Checkpoint 6: the slowest single photo upload and how many photos the task uploaded, so the
    # upload stage can be judged per photo as well as per task.
    upload_photo_max_ms: float | None = None
    photos: int | None = None


class AppState:
    """Everything the endpoints share. Replaced by a database in Checkpoint 4."""

    def __init__(self, verifier, upload_dir: Path, store: ChallengeStore, anticheat: AntiCheat, budget: Budget,
                 device_log: Path, tasks: TaskStore, holds, policy=None, second_verifier=None, presence=None,
                 latency_log: Path | None = None):
        self.upload_dir = upload_dir
        self.device_log = device_log
        self.latency_log = latency_log or device_log.with_name("latency_reports.jsonl")
        self.presence = presence  # a LLMOnlyVerifier(prompt='presence'); None keeps the before/after verdict
        self.store = store
        self.tasks = tasks
        self.holds = holds
        self.challenge_views: dict[str, tuple[str, int]] = {}  # challenge id -> (task id, view index)
        self.anticheat = anticheat
        self.captures: dict[str, Capture] = {}
        self.history: dict[str, list[Path]] = {}  # user -> AFTER photos already submitted, oldest first
        self._pending_history: dict[str, list[Path]] = {}  # pair_id -> history for the call in flight
        self.lock = threading.Lock()
        self.verifier = verifier
        self.pipeline = RealtimeVerifier(
            verifier, budget=budget, anticheat=anticheat,
            history_for=lambda sub: self._pending_history.get(sub.pair_id, []),
            policy=policy, second_verifier=second_verifier,
        )

    def settings(self) -> dict:
        """What the app really sends to the model (Checkpoint 6: report claims must match this)."""
        def side(v):
            return getattr(v, "max_image_side", None)

        second = self.pipeline.second_verifier
        return {"model": getattr(self.verifier, "model", None), "image_side": side(self.verifier),
                "second_call": second is not None, "second_call_image_side": side(second),
                "presence_image_side": side(self.presence),
                "task_scene_min": self.anticheat.config.task_scene_min,
                "scene_max_score": self.anticheat.config.scene_max_score,
                # Checkpoint 6: where multi-view and time-spread tasks are saved; None means not saved
                "collect_dir": os.environ.get("BORD_COLLECT_DIR") or None}

    def run_pipeline(self, sub: Submission, history: list[Path], evidence: ChallengeEvidence):
        self._pending_history[sub.pair_id] = history
        try:
            return self.pipeline.verify(sub, evidence)
        finally:
            self._pending_history.pop(sub.pair_id, None)


def _default_verifier():
    if os.environ.get("BORD_PROVIDER") == "anthropic":
        # Claude through the Anthropic API (ANTHROPIC_API_KEY), the model of the CP3 to CP5 runs.
        from .verifier import DEFAULT_MODEL, LLMOnlyVerifier

        # 1024 px is the Checkpoint 5 setting the cost and latency runs were made with.
        return LLMOnlyVerifier(model=os.environ.get("BORD_MODEL") or DEFAULT_MODEL,
                               max_image_side=int(os.environ.get("BORD_IMAGE_SIDE", CLAUDE_IMAGE_SIDE)),
                               timeout_s=Budget().llm_s)
    return QwenVerifier(
        provider=os.environ.get("BORD_PROVIDER", "ollama"),
        model=os.environ.get("BORD_MODEL") or None,
        max_image_side=int(os.environ.get("BORD_IMAGE_SIDE", "1568")),
        timeout_s=Budget().llm_s,
    )


def _default_second_verifier():
    """The short per-region second call (Assumption 7), only with BORD_SECOND_CALL=1 when Claude serves.

    Checkpoint 6: OFF by default. On its own it stopped 1 of 20 staged-partial attacks and wrongly held
    no honest pair, but doubled the honest cost to $0.0242 (over the $0.02 of Assumption 2) and added
    2.5 s at p50 (results/second_call_value_20261201T035747Z)."""
    if os.environ.get("BORD_PROVIDER") != "anthropic" or os.environ.get("BORD_SECOND_CALL", "0") != "1":
        return None
    from .verifier import DEFAULT_MODEL, LLMOnlyVerifier

    return LLMOnlyVerifier(model=os.environ.get("BORD_MODEL") or DEFAULT_MODEL, prompt="regions_short",
                           max_image_side=int(os.environ.get("BORD_IMAGE_SIDE", CLAUDE_IMAGE_SIDE)),
                           timeout_s=Budget().llm_s)


def _env_anticheat() -> AntiCheat:
    """The default checks, with the Checkpoint 6 cuts when the environment sets them."""
    def cut(name: str, default: float) -> float | None:
        value = os.environ.get(name, str(default))
        return None if value in ("", "off") else float(value)

    return AntiCheat(AntiCheatConfig(task_scene_min=cut("BORD_TASK_SCENE_MIN", TASK_SCENE_MIN),
                                     scene_max_score=cut("BORD_SCENE_MAX", SCENE_MAX)))


def create_app(verifier=None, upload_dir: Path | None = None, store: ChallengeStore | None = None,
               anticheat: AntiCheat | None = None, device_log: Path | None = None,
               tasks: TaskStore | None = None, holds=None, policy=None, second_verifier=None,
               presence=None) -> FastAPI:
    """Build the app. Tests pass a fake verifier, a store with a fake clock and simulated holds.

    Checkpoint 5: ``policy`` (bord.policy.Policy, or BORD_POLICY=path/to/policy.json) turns the
    decision into the fused two-threshold score; ``second_verifier`` runs the short per-region
    prompt after a 'completed' first verdict; ``presence`` judges time-spread sessions."""
    if presence is None and verifier is None and os.environ.get("BORD_PROVIDER") == "anthropic":
        # Time-spread sessions get their own verdict question (Checkpoint 5) when Claude serves.
        from .verifier import DEFAULT_MODEL, LLMOnlyVerifier

        # Checkpoint 6: the presence call sends the same image size as the pair verdict.
        presence = LLMOnlyVerifier(model=os.environ.get("BORD_MODEL") or DEFAULT_MODEL, prompt="presence",
                                   max_image_side=int(os.environ.get("BORD_IMAGE_SIDE", CLAUDE_IMAGE_SIDE)),
                                   timeout_s=Budget().llm_s)
    if second_verifier is None and verifier is None:
        second_verifier = _default_second_verifier()
    if policy is None and os.environ.get("BORD_POLICY"):
        policy = Policy.load(Path(os.environ["BORD_POLICY"]))
    state = AppState(
        verifier or _default_verifier(),
        upload_dir or Path(os.environ.get("BORD_UPLOADS", "uploads")),
        store or ChallengeStore(),
        anticheat or _env_anticheat(),
        Budget(),
        device_log or Path(os.environ.get("BORD_DEVICE_LOG", "../data/device_tests.jsonl")),
        tasks or TaskStore(),
        holds or default_holds(ledger_path=Path(os.environ.get("BORD_LEDGER", "../data/ledger.jsonl"))),
        policy=policy, second_verifier=second_verifier, presence=presence,
    )
    state.upload_dir.mkdir(parents=True, exist_ok=True)
    state.device_log.parent.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="BORD")
    app.state.bord = state

    def _task(task_id: str, user_id: str | None = None):
        try:
            return state.tasks.get(task_id, user_id)
        except TaskError as e:
            raise HTTPException(e.status, str(e)) from e

    def _settle_hold(task, decision: str) -> str | None:
        """Move the money for a decision; returns an error text if Stripe failed.
        A hold decision moves nothing: the authorization stays for manual review."""
        try:
            if decision == RELEASE:
                state.holds.release(task.hold_id, task.id)
            elif decision == FORFEIT:
                state.holds.forfeit(task.hold_id, task.id)
        except HoldError as e:
            return str(e)
        return None

    @app.post("/api/challenges")
    def issue_challenge(req: ChallengeRequest) -> dict:
        if req.role not in ROLES:
            raise HTTPException(422, f"role must be one of {ROLES}")
        angle = None
        if req.task_id is not None:
            task = _task(req.task_id, req.user_id)
            if task.task_type != "multi_view" or req.role not in ("before", "after"):
                raise HTTPException(422, "task_id only applies to before/after captures of a multi_view task")
            if req.view_index is None or not 0 <= req.view_index < task.n_views:
                raise HTTPException(422, f"view_index must be 0 to {task.n_views - 1}")
            angle = task.view_prompts[req.view_index]
        challenge = state.store.issue(req.user_id, req.role, angle)
        if req.task_id is not None:
            with state.lock:
                state.challenge_views[challenge.id] = (req.task_id, req.view_index)
        return challenge.public()

    @app.post("/api/captures")
    def upload_capture(
        user_id: str = Form(...),
        role: str = Form(...),
        challenge_id: str = Form(...),
        code: str = Form(...),
        photo: UploadFile = File(...),
        frame_hash: str = Form(""),        # Checkpoint 5: the browser's dhash of this frame (16 hex)
        liveness: float | None = Form(None),   # mean luminance change between two live frames
        checks_ms: float | None = Form(None),  # how long the in-browser checks took
    ) -> dict:
        if role not in ROLES:
            raise HTTPException(422, f"role must be one of {ROLES}")
        # Redeem first: the server timestamp is when the capture arrived, not when it was decoded.
        redemption = state.store.redeem(challenge_id, code, user_id, role)
        data = photo.file.read(MAX_PHOTO_BYTES + 1)
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo too large")
        capture_id = secrets.token_urlsafe(10)
        path = state.upload_dir / f"{capture_id}.img"
        path.write_bytes(data)
        try:
            with Image.open(path) as img:
                if img.format not in ALLOWED_FORMATS:
                    raise ValueError(f"unsupported format {img.format}")
                img.verify()
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            path.unlink(missing_ok=True)
            raise HTTPException(422, f"not a usable photo: {e}") from e
        # Pillow chooses the decoder from the bytes, not the name; keep a matching extension.
        with Image.open(path) as img:
            suffix = ".jpg" if img.format == "JPEG" else ".png"
        final = path.with_suffix(suffix)
        path.rename(final)
        # Read the code back out of the pixels. Done on upload, so it is off the verdict's
        # critical path; the anti-cheating stage only compares the stored result.
        stamp = check_stamp(final, code)
        browser = browser_report(final, frame_hash, liveness, checks_ms)  # recomputed from the bytes
        with state.lock:
            task_id, view_index = state.challenge_views.pop(challenge_id, (None, None))
            state.captures[capture_id] = Capture(capture_id, user_id, role, final, redemption, stamp,
                                                 task_id, view_index, browser)
        return {"capture_id": capture_id, "challenge_ok": redemption.ok, "reason": redemption.reason,
                "received_at": redemption.received_at, "stamp_ok": stamp.ok,
                "browser_ok": None if browser is None else bool(browser["hash_ok"] and browser["live"] is not False)}

    @app.post("/api/submissions")
    def submit(req: SubmissionRequest) -> dict:
        with state.lock:
            before = state.captures.get(req.before_capture_id)
            after = state.captures.get(req.after_capture_id)
            if before is None or after is None:
                raise HTTPException(404, "unknown or already used capture")
            if before.user_id != req.user_id or after.user_id != req.user_id:
                raise HTTPException(403, "capture belongs to another user")
            if before.role != "before" or after.role != "after":
                raise HTTPException(422, "need a before capture and an after capture")
            # A capture can back one submission only.
            del state.captures[before.id], state.captures[after.id]
            history = list(state.history.get(req.user_id, []))

        def iso(ts: float) -> str:
            return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")

        sub = Submission(
            pair_id=f"{req.user_id}-{secrets.token_hex(4)}",
            set="honest",  # ground truth is unknown in production; the label below is not used
            task_type="single_scene",
            task_description=req.task_description,
            before_path=before.path,
            after_path=after.path,
            label="completed",
            adversarial_category=None,
            base_pair_id=None,
            capture_source="browser",
            before_captured_at=iso(before.redemption.received_at),
            after_captured_at=iso(after.redemption.received_at),
        )
        evidence = ChallengeEvidence(before.redemption, after.redemption, before.stamp, after.stamp,
                                     before.browser, after.browser)
        result = state.run_pipeline(sub, history, evidence)
        with state.lock:
            state.history.setdefault(req.user_id, []).append(after.path)
        return {
            "submission_id": sub.pair_id,
            "decision": result.decision,        # release | forfeit | hold
            "verdict": result.verdict,
            "confidence": result.confidence,
            "reason": result.reason,
            "error": result.error,
            "deadline_missed": result.deadline_missed,
            "flagged_by": result.anticheat.get("flagged_by", []),
            "signals": result.anticheat.get("signals", []),
            "stages": result.stages,
            "server_s": result.latency_s,
        }

    @app.post("/api/latency-reports")
    def latency_report(report: LatencyReport) -> dict:
        """Checkpoint 5: one phone's timings of the browser stages and of the whole verdict, appended
        to data/latency_reports.jsonl (commit it as evidence; bord.latency_report summarizes it)."""
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **report.model_dump()}
        record["user_agent"] = record["user_agent"][:300]
        record["server"] = state.settings()  # Checkpoint 6: which setup produced this timing
        with state.lock, state.latency_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return {"ok": True}

    @app.post("/api/device-reports")
    def device_report(
        user_agent: str = Form(...),
        label: str = Form(""),
        capture_ms: float | None = Form(None),
        photo: UploadFile = File(...),
    ) -> dict:
        """Assumption 3 device test: does a frame captured with getUserMedia carry EXIF?

        The frontend's /?device-test page posts one captured frame from each phone. The server
        inspects the bytes itself rather than trusting a client-side claim, appends one line to
        the device log (commit it as evidence) and deletes the photo.
        """
        data = photo.file.read(MAX_PHOTO_BYTES + 1)
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo too large")
        probe = state.upload_dir / f"probe-{secrets.token_hex(6)}.img"
        probe.write_bytes(data)
        try:
            with Image.open(probe) as img:
                fmt, size, exif_tags = img.format, list(img.size), len(img.getexif())
            meta = file_metadata(probe)
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            raise HTTPException(422, f"not a usable photo: {e}") from e
        finally:
            probe.unlink(missing_ok=True)
        record = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "user_agent": user_agent[:300], "label": label[:100], "format": fmt, "size": size,
            "bytes": len(data), "exif_tag_count": exif_tags, **meta,
            "carries_exif": exif_tags > 0,
            "capture_ms": capture_ms,
        }
        with state.lock, state.device_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    # --- tasks, wagers and deadlines (Checkpoint 4) ---------------------------------------

    def _sweep() -> list[dict]:
        """Forfeit every wager whose deadline passed with no submission."""
        out = []
        for task in state.tasks.expire_overdue():
            error = _settle_hold(task, FORFEIT)
            out.append({"task_id": task.id, "decision": FORFEIT, "error": error})
        return out

    @app.post("/api/tasks")
    def create_task(req: TaskRequest) -> dict:
        try:
            task = state.tasks.create(req.user_id, req.description, req.task_type, req.wager_cents,
                                      req.deadline_s, req.n_views, req.session_s, req.n_checkins)
        except TaskError as e:
            raise HTTPException(e.status, str(e)) from e
        try:
            hold = state.holds.authorize(task.id, task.wager_cents)
        except HoldError as e:
            state.tasks.payment_failed(task.id, str(e))
            raise HTTPException(402, f"the wager could not be held: {e}") from e
        task = state.tasks.activate(task.id, hold.id)
        return {"task": task.public(state.tasks.clock()), "hold": hold.to_dict(), "payments": state.holds.mode}

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str, user_id: str) -> dict:
        _sweep()
        return _task(task_id, user_id).public(state.tasks.clock())

    @app.post("/api/tasks/sweep")
    def sweep_tasks() -> dict:
        return {"expired": _sweep()}

    @app.post("/api/tasks/{task_id}/session")
    def start_session(task_id: str, req: UserRequest) -> dict:
        try:
            task = state.tasks.start_session(task_id, req.user_id)
        except TaskError as e:
            raise HTTPException(e.status, str(e)) from e
        return task.public(state.tasks.clock())

    @app.post("/api/tasks/{task_id}/checkins")
    def add_checkin(task_id: str, req: CheckinRequest) -> dict:
        _task(task_id, req.user_id)
        with state.lock:
            cap = state.captures.get(req.capture_id)
            if cap is None:
                raise HTTPException(404, "unknown or already used capture")
            if cap.user_id != req.user_id:
                raise HTTPException(403, "capture belongs to another user")
            if cap.role != "checkin":
                raise HTTPException(422, "need a checkin capture")
            del state.captures[cap.id]
        if not cap.redemption.ok or not cap.stamp.ok:
            # Not counted: the check-in stays missing and the final check holds the task.
            return {"ok": False, "index": None,
                    "reason": f"challenge {cap.redemption.reason}, stamp {'ok' if cap.stamp.ok else 'not read'}"}
        try:
            return state.tasks.record_checkin(task_id, req.user_id, cap.id, cap.redemption.received_at,
                                              str(cap.path), retake=req.retake)
        except TaskError as e:
            raise HTTPException(e.status, str(e)) from e

    @app.post("/api/tasks/{task_id}/submit")
    def submit_task(task_id: str, req: TaskSubmitRequest) -> dict:
        task = _task(task_id, req.user_id)
        n = task.n_views if task.task_type == "multi_view" else 1
        if len(req.before_capture_ids) != n or len(req.after_capture_ids) != n:
            raise HTTPException(422, f"this task needs {n} before and {n} after capture(s)")
        try:
            task = state.tasks.begin_submit(task_id, req.user_id)
        except TaskError as e:
            if e.code == "deadline_passed":
                _sweep()  # forfeits this wager now rather than at the next sweep
            raise HTTPException(e.status, str(e)) from e

        try:
            with state.lock:
                befores = [state.captures.get(i) for i in req.before_capture_ids]
                afters = [state.captures.get(i) for i in req.after_capture_ids]
                if any(c is None for c in befores + afters):
                    raise HTTPException(404, "unknown or already used capture")
                if any(c.user_id != req.user_id for c in befores + afters):
                    raise HTTPException(403, "capture belongs to another user")
                if any(c.role != "before" for c in befores) or any(c.role != "after" for c in afters):
                    raise HTTPException(422, "need before captures and after captures")
                if task.task_type == "multi_view":
                    for group in (befores, afters):
                        if any(c.task_id != task.id for c in group) or {c.view_index for c in group} != set(range(n)):
                            raise HTTPException(422, "each angle needs exactly one capture taken for this task")
                        group.sort(key=lambda c: c.view_index)
                for c in befores + afters:
                    del state.captures[c.id]
                history = list(state.history.get(req.user_id, []))
        except HTTPException:
            state.tasks.abort_submit(task_id)
            raise

        def iso(ts: float) -> str:
            return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")

        def pair(i: int):
            b, a = befores[i], afters[i]
            sub = Submission(
                pair_id=f"{task.id}-v{i}", set="honest", task_type=task.task_type,
                task_description=task.description if n == 1 else f"{task.description} (view {i + 1}: {task.view_prompts[i]})",
                before_path=b.path, after_path=a.path, label="completed", adversarial_category=None,
                base_pair_id=None, capture_source="browser",
                before_captured_at=iso(b.redemption.received_at), after_captured_at=iso(a.redemption.received_at),
            )
            evidence = ChallengeEvidence(b.redemption, a.redemption, b.stamp, a.stamp, b.browser, a.browser)
            return sub, evidence

        def run(i: int):
            sub, evidence = pair(i)
            return state.run_pipeline(sub, history, evidence)

        session = None
        try:
            if task.task_type == "time_spread" and state.presence is not None and task.checkins:
                # Checkpoint 5: a session has no end state, so the verdict question is "was the
                # person at the activity at every check-in", not the before/after one.
                # Checkpoint 6: the before/after pair supplies only its anti-cheating signals and
                # makes no model call (it was paid for and thrown away), and the presence call
                # runs inside the same 8 s server deadline as a pair (bord.realtime).
                sub, evidence = pair(0)
                paths = [Path(task.checkins[i]["path"]) for i in sorted(task.checkins)]
                state._pending_history[sub.pair_id] = history
                try:
                    session = state.pipeline.verify_session(sub, evidence, state.presence,
                                                            befores[0].path, paths)
                finally:
                    state._pending_history.pop(sub.pair_id, None)
                results = [session]
            else:
                # The pairs run side by side, so n views cost one LLM call of wall-clock time,
                # not n, and each pair keeps its own 8 s server deadline.
                with ThreadPoolExecutor(max_workers=n) as pool:
                    results = list(pool.map(run, range(n)))
        except Exception:
            state.tasks.abort_submit(task_id)
            raise

        if session is not None:
            decision = session_decision(session, bool(session.anticheat.get("flagged")))
            if session.deadline_missed:
                decision = HOLD  # firm deadline: a late verdict is not acted on
            session.decision = decision
            reasons = [f"session check: {session.reason or session.error or 'no reason given'}"]
        else:
            decision = combine_decisions([r.decision for r in results])
            reasons = [r.reason for r in results if r.reason]
        extra = None
        if task.task_type == "multi_view":
            extra = check_multi_view([a.path for a in afters])
        elif task.task_type == "time_spread":
            extra = check_time_spread(task, befores[0].path, state.anticheat.config)
        if extra is not None:
            reasons.append(extra.detail)
            if not extra.ok and decision == RELEASE:
                decision = HOLD  # like every signal, a failure here can stop a release but not forfeit one

        # Checkpoint 5: the decision is recorded first, inside the verdict deadline, and the Stripe
        # call settles the hold right after it (a capture took 0.72 s, over the 0.5 s decision stage).
        t_decided = state.tasks.clock()
        reason = "; ".join(reasons)
        if decision != REQUEST_MORE:
            with state.lock:
                state.history.setdefault(req.user_id, []).extend(a.path for a in afters)
        task = state.tasks.settle(task_id, decision, reason)
        t_money = state.tasks.clock()
        money_error = _settle_hold(task, decision)
        if money_error:
            decision = HOLD
            task = state.tasks.record_payment_failure(task_id, money_error)
            reason = task.reason
        settle_s = state.tasks.clock() - t_money
        response = {
            "verdict_s": max(r.latency_s for r in results),
            "settle_s": settle_s,  # the Stripe call, after the decision was recorded
            "task": task.public(state.tasks.clock()),
            "decision": decision,
            "reason": reason,
            "pairs": [{"view": i, "decision": r.decision, "verdict": r.verdict, "confidence": r.confidence,
                       "flagged_by": r.anticheat.get("flagged_by", []), "deadline_missed": r.deadline_missed,
                       "flags": [{"name": g.get("name"), "detail": g.get("detail")}
                                 for g in r.anticheat.get("signals", []) if g.get("flagged")],
                       "server_s": r.latency_s} for i, r in enumerate(results)],
            "task_check": None if extra is None else {"ok": extra.ok, "detail": extra.detail},
            "money": {"event": {RELEASE: "hold_cancelled", FORFEIT: "captured_to_charity", HOLD: "hold_kept",
                                REQUEST_MORE: "hold_kept"}[decision],
                      "error": money_error},
            "more_evidence": decision == REQUEST_MORE,  # retake or add a view, then submit again
            "server_s": max(r.latency_s for r in results) + (t_money - t_decided) + settle_s,
        }
        collect_dir = os.environ.get("BORD_COLLECT_DIR")
        if collect_dir and task.task_type in ("multi_view", "time_spread"):
            try:
                collect_task(Path(collect_dir), task, befores, afters, response)
            except OSError as e:  # collecting is for the dataset; it never fails a submission
                response["collect_error"] = str(e)
        return response

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "model": state.pipeline.model, "settings": state.settings()}

    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app


_APP: FastAPI | None = None


# `uvicorn bord.api:app` builds the default app on first access, so importing this module
# (tests, tooling) neither creates an uploads folder nor builds a model client.
def __getattr__(name: str):
    global _APP
    if name == "app":
        if _APP is None:
            _APP = create_app()
        return _APP
    raise AttributeError(name)
