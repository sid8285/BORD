"""False-hold rate on honest multi-view and time-spread submissions (Checkpoint 4, Assumption 6).

The course branch added the two task types and their cross-photo checks
(bord.task_checks) but never measured them on real photos. A check that holds honest
users' wagers for manual review is a cost too, so Assumption 6 sets a falsifiable target:
**at most 10% of honest, completed multi-view and time-spread submissions end as a hold,
measured on at least 20 of each type.**

Two commands (from ``backend/``):

``plan``: draws a time-spread task's check-in schedule the same way the server does
(bord.tasks.schedule_checkins), adds the task to ``data/tasks.jsonl`` and prints when to
take each photo. The BEFORE photo starts the session; check-ins are matched to their
windows by the photos' EXIF capture times, exactly as the server matches them by
arrival time::

    python -m bord.task_eval plan --data ../data --task-id ts01 --description "Study at the desk" --session-s 1200 --checkins 3

``run``: verifies every task in ``data/tasks.jsonl`` and writes ``results/tasks_<time>/``
(``tasks.jsonl`` per task, ``summary.json`` with the false-hold rate per type and the
Assumption 6 status). ``--provider none`` (the default) measures what the deterministic
checks alone hold: the anti-cheating signals on each pair plus the cross-photo checks,
with the verdict taken as "completed". ``--provider anthropic`` adds the real LLM call per
pair through the real-time pipeline, which is the number the assumption is judged on::

    python -m bord.task_eval run --data ../data --out ../results
    python -m bord.task_eval run --data ../data --out ../results --provider anthropic

Row format (paths relative to ``data/``)::

    {"task_id": "mv01", "task_type": "multi_view", "description": "Make the bed",
     "views": [{"angle": "from the left", "before": "tasks/mv01/v1_before.jpg", "after": "tasks/mv01/v1_after.jpg"}, ...]}
    {"task_id": "ts01", "task_type": "time_spread", "description": "Study at the desk", "session_s": 1200,
     "checkin_offsets": [312.4, 655.0, 901.7], "before": "tasks/ts01/before.jpg", "after": "tasks/ts01/after.jpg",
     "checkins": ["tasks/ts01/c1.jpg", "tasks/ts01/c2.jpg", "tasks/ts01/c3.jpg"]}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from .anticheat import AntiCheat, AntiCheatConfig
from .dataset import Submission
from .evaluate import _check, _proportion, _significant, host_info
from .realtime import FORFEIT, HOLD, RELEASE, Budget, RealtimeVerifier
from .task_checks import check_multi_view, check_time_spread, combine_decisions
from .tasks import CHECKIN_WINDOW_S, MAX_CHECKINS, MIN_CHECKINS, Task, schedule_checkins

A6_MAX_FALSE_HOLD = 0.10
A6_MIN_PER_TYPE = 20
TYPES = ("multi_view", "time_spread")
EXIF_IFD, DATETIME_ORIGINAL, DATETIME = 0x8769, 36867, 306


def capture_time(path: Path) -> float:
    """EXIF capture time in seconds (local time is fine: only differences are used)."""
    with Image.open(path) as img:
        exif = img.getexif()
        raw = exif.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME)
    if not raw:
        raise ValueError(f"{path} has no EXIF capture time; time-spread photos need one")
    return datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


class _AlwaysCompleted:
    """--provider none: the verdict is 'completed', so only the checks can hold a task."""

    model = "none"

    def prepare(self, sub):
        return []

    def call(self, sub, content, timeout_s):
        from .verifier import VerifierResult
        return VerifierResult(sub.pair_id, "completed", 1.0, "checks only (no LLM)", 0.0, model="none")


@dataclass
class Outcome:
    decision: str
    pair_decisions: list[str]
    task_check: dict
    reasons: list[str]
    cost_usd: float
    session: dict | None = None  # Checkpoint 5: the presence verdict of a time-spread session


def _sub(task_id: str, i: int, task_type: str, description: str, before: Path, after: Path) -> Submission:
    return Submission(pair_id=f"{task_id}-v{i}", set="honest", task_type=task_type, task_description=description,
                      before_path=before, after_path=after, label="completed", adversarial_category=None,
                      base_pair_id=None, capture_source="phone", before_captured_at="", after_captured_at="")


def _checkin_times(row: dict, data: Path, before: Path) -> tuple[float, list[float]]:
    """Session start and each check-in's arrival time. Phone-camera rows (CP4 pilot) use EXIF
    capture times. App rows (``source: app``, bord.collect) have no EXIF, since getUserMedia
    frames carry none; their ``checkin_offsets`` are the server's arrival times relative to the
    session start, so the start is 0 and check-in k arrived at offset k."""
    if row.get("source") == "app":
        return 0.0, [float(o) for o in row["checkin_offsets"]]
    return capture_time(before), [capture_time(data / p) for p in row["checkins"]]


def evaluate_task(row: dict, data: Path, pipeline: RealtimeVerifier, anticheat: AntiCheat,
                  presence=None) -> Outcome:
    task_type = row["task_type"]
    if task_type == "multi_view":
        views = row["views"]
        subs = [_sub(row["task_id"], i, task_type, f"{row['description']} (view {i + 1}: {v['angle']})",
                     data / v["before"], data / v["after"]) for i, v in enumerate(views)]
        results = [pipeline.verify(s) for s in subs]
        extra = check_multi_view([s.after_path for s in subs])
    elif task_type == "time_spread":
        before, after = data / row["before"], data / row["after"]
        start, times = _checkin_times(row, data, before)
        task = Task(id=row["task_id"], user_id="eval", description=row["description"], task_type=task_type,
                    wager_cents=500, created_at=start, deadline_at=start + 7 * 24 * 3600,
                    session_s=float(row["session_s"]), n_checkins=len(row["checkin_offsets"]),
                    session_started_at=start, checkin_offsets=tuple(row["checkin_offsets"]))
        # The server's rule (TaskStore.record_checkin): a photo fills the first open window it
        # arrived in; one outside every window is not counted.
        for path, t in zip(row["checkins"], times):
            for i in range(len(task.checkin_offsets)):
                opens, closes = task.checkin_window(i)
                if i not in task.checkins and opens <= t <= closes:
                    task.checkins[i] = {"capture_id": path, "received_at": t, "path": str(data / path)}
                    break
        subs = [_sub(row["task_id"], 0, task_type, row["description"], before, after)]
        extra = check_time_spread(task, before, anticheat.config)
        if presence is not None and task.checkins:
            # As the app does it (bord.api submit_task): the session's own verdict question decides,
            # and the before/after pair contributes only its anti-cheating flags. Checkpoint 6: that
            # pair makes no model call, and the presence call runs inside the 8 s server deadline.
            from .api import session_decision

            session = pipeline.verify_session(subs[0], None, presence, before,
                                              [Path(task.checkins[i]["path"]) for i in sorted(task.checkins)])
            results = [session]
            decision = session_decision(session, bool(session.anticheat.get("flagged")))
            if session.deadline_missed:
                decision = HOLD
            if not extra.ok and decision == RELEASE:
                decision = HOLD
            reasons = [f"session: {session.verdict} {session.confidence} {session.reason or session.error}"]
            reasons += [] if extra.ok else [extra.detail]
            for r in results:
                if r.anticheat.get("flagged_by"):
                    reasons.append(f"{r.pair_id}: flagged by {', '.join(r.anticheat['flagged_by'])}")
            session.decision = decision
            return Outcome(decision, [r.decision for r in results], {"ok": extra.ok, "detail": extra.detail},
                           reasons, session.cost_usd,
                           {"verdict": session.verdict, "confidence": session.confidence,
                            "error": session.error, "latency_s": session.latency_s,
                            "deadline_missed": session.deadline_missed})
        results = [pipeline.verify(subs[0])]
    else:
        raise ValueError(f"task_eval measures multi_view and time_spread tasks, got {task_type!r}")

    decision = combine_decisions([r.decision for r in results])
    if not extra.ok and decision == RELEASE:
        decision = HOLD
    reasons = [r.reason for r in results if r.decision != RELEASE] + ([] if extra.ok else [extra.detail])
    for r in results:
        if r.anticheat.get("flagged_by"):
            reasons.append(f"{r.pair_id}: flagged by {', '.join(r.anticheat['flagged_by'])}")
    return Outcome(decision, [r.decision for r in results], {"ok": extra.ok, "detail": extra.detail}, reasons,
                   sum(r.cost_usd for r in results))


def summarize(records: list[dict]) -> dict:
    out = {}
    for t in TYPES:
        rows = [r for r in records if r["task_type"] == t]
        held = _proportion(sum(r["decision"] != RELEASE for r in rows), len(rows))
        rate, ci = held["rate"], held["ci95"]
        point_ok = None if rate is None else rate <= A6_MAX_FALSE_HOLD
        ci_all = None if ci is None else ci[1] <= A6_MAX_FALSE_HOLD
        ci_any = None if ci is None else ci[0] <= A6_MAX_FALSE_HOLD
        out[t] = {"false_hold": held, "status": _check(point_ok, ci_all, ci_any),
                  "significant": _significant(point_ok, ci_all, ci_any),
                  "enough_tasks": len(rows) >= A6_MIN_PER_TYPE,
                  "forfeited": sum(r["decision"] == FORFEIT for r in rows),
                  "held_by_task_check": sum(not r["task_check"]["ok"] for r in rows)}
    return out


def swapped_checkin_attacks(rows: list[tuple[Path, dict]]) -> list[tuple[Path, dict]]:
    """Checkpoint 5: two attacks per honest time-spread session, keeping its own start and end
    photos and timing but replacing its check-ins with another session's:

    - ``swapped_far``: from the session whose start photo looks least like this one (lowest
      scene similarity), i.e. check-ins taken somewhere else entirely;
    - ``swapped_near``: from the session whose start photo looks most like this one, usually the
      same room on another day or another activity, which the pixel check cannot tell apart.

    A release is a fooled verdict. Deterministic."""
    from .imaging import load_thumb, scene_similarity

    ts = [(d, r) for d, r in rows if r["task_type"] == "time_spread"]
    starts = [load_thumb(d / r["before"]) for d, r in ts]
    out = []
    for i, (d, r) in enumerate(ts):
        others = [(scene_similarity(starts[i], starts[j])["score"], j) for j in range(len(ts)) if j != i]
        if not others:
            break
        for name, (_, j) in (("swapped_far", min(others)), ("swapped_near", max(others))):
            out.append((d, _swap(d, r, ts[j], name)))
    return out


def _swap(d: Path, r: dict, other: tuple[Path, dict], name: str) -> dict:
        d2, r2 = other
        n = min(len(r["checkins"]), len(r2["checkins"]))
        attack = {**r, "task_id": f"{r['task_id']}-{name}", "attack": name,
                  "attack_source": r2["task_id"],
                  "checkins": [str((d2 / c).resolve().relative_to(d.resolve(), walk_up=True)) for c in r2["checkins"][:n]],
                  "checkin_offsets": r["checkin_offsets"][:n]}
        if r.get("source") != "app":
            # A camera-pilot session matches check-ins by EXIF time; the swapped photos carry the
            # other session's times, so give them this session's arrival times instead.
            attack["source"] = "app"
            start = capture_time(d / r["before"])
            attack["checkin_offsets"] = [capture_time(d / c) - start for c in r["checkins"][:n]]
        return attack


def summarize_attacks(records: list[dict]) -> dict:
    rows = [r for r in records if r.get("attack")]
    by: dict[str, dict] = {}
    for name in sorted({r["attack"] for r in rows}):
        sub = [r for r in rows if r["attack"] == name]
        by[name] = {"released": _proportion(sum(r["decision"] == RELEASE for r in sub), len(sub)),
                    "forfeited": sum(r["decision"] == FORFEIT for r in sub)}
    return by


def cmd_plan(args) -> int:
    if not MIN_CHECKINS <= args.checkins <= MAX_CHECKINS:
        raise SystemExit(f"--checkins must be {MIN_CHECKINS} to {MAX_CHECKINS}")
    offsets = list(schedule_checkins(args.session_s, args.checkins, random.SystemRandom()))
    folder = f"tasks/{args.task_id}"
    row = {"task_id": args.task_id, "task_type": "time_spread", "description": args.description,
           "session_s": args.session_s, "checkin_offsets": offsets,
           "before": f"{folder}/before.jpg", "after": f"{folder}/after.jpg",
           "checkins": [f"{folder}/c{i + 1}.jpg" for i in range(args.checkins)]}
    manifest = args.data / "tasks.jsonl"
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"Added {args.task_id} to {manifest}. Photos go in {args.data / folder}.")
    print("0:00  BEFORE photo (this starts the session)")
    for i, off in enumerate(offsets):
        m, s = divmod(int(off), 60)
        print(f"{m}:{s:02d}  check-in {i + 1} (window closes {int(CHECKIN_WINDOW_S)} s later)")
    m, s = divmod(int(args.session_s), 60)
    print(f"{m}:{s:02d}  AFTER photo (any time after the session ends)")
    return 0


def cmd_run(args) -> int:
    rows = []
    for data in args.data:
        excluded = json.loads((data / "excluded.json").read_text(encoding="utf-8")) if (data / "excluded.json").exists() else {}
        for line in (data / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["task_id"] not in excluded:
                    rows.append((data, row))
    if args.attacks:
        rows += swapped_checkin_attacks(rows)
    anticheat = AntiCheat(AntiCheatConfig(task_scene_min=args.task_scene_min))
    presence = None
    second = None
    if args.provider == "anthropic":
        from .verifier import LLMOnlyVerifier, require_api_key
        require_api_key()
        model = LLMOnlyVerifier(timeout_s=Budget().llm_s, max_image_side=args.max_image_side)
        if args.second_call:
            second = LLMOnlyVerifier(timeout_s=Budget().llm_s, prompt="regions_short",
                                     max_image_side=args.max_image_side)
        if not args.no_presence:
            presence = LLMOnlyVerifier(prompt="presence", timeout_s=Budget().llm_s,
                                       max_image_side=args.max_image_side)  # as the app (CP6)
    else:
        model = _AlwaysCompleted()
    pipeline = RealtimeVerifier(model, anticheat=anticheat, second_verifier=second)
    started = datetime.now(timezone.utc)
    out_dir = args.out / ("tasks_" + started.strftime("%Y%m%dT%H%M%SZ") + f"_{model.model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with (out_dir / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for data, row in rows:
            o = evaluate_task(row, data, pipeline, anticheat, presence)
            rec = {"task_id": row["task_id"], "task_type": row["task_type"], "decision": o.decision,
                   "pair_decisions": o.pair_decisions, "task_check": o.task_check, "reasons": o.reasons,
                   "cost_usd": o.cost_usd, "source": row.get("source", "camera"), "session": o.session,
                   "attack": row.get("attack")}
            records.append(rec)
            fh.write(json.dumps(rec) + "\n")
            print(f"{row['task_id']}: {o.decision} ({o.task_check['detail']})", file=sys.stderr)
    summary = {"run": {"started_at": started.isoformat(), "provider": args.provider, "model": model.model,
                       "host": host_info(), "tasks": len(records),
                       "data": [str(d) for d in args.data], "presence": presence is not None,
                       "max_image_side": args.max_image_side, "second_call": second is not None,
                       "anticheat": __import__("dataclasses").asdict(anticheat.config)},
               "assumption_6": {"threshold": A6_MAX_FALSE_HOLD, "min_per_type": A6_MIN_PER_TYPE,
                                **summarize([r for r in records if not r.get("attack")])},
               "attacks": summarize_attacks(records),
               "cost_usd": sum(r["cost_usd"] for r in records)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["assumption_6"], indent=2))
    print(f"wrote {out_dir}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Honest multi-view / time-spread false-hold rate (Assumption 6).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="draw a time-spread check-in schedule and add the task to tasks.jsonl")
    p.add_argument("--data", default=Path("data"), type=Path)
    p.add_argument("--task-id", required=True)
    p.add_argument("--description", required=True)
    p.add_argument("--session-s", default=1200.0, type=float)
    p.add_argument("--checkins", default=3, type=int)
    r = sub.add_parser("run", help="verify every task in tasks.jsonl")
    r.add_argument("--data", default=[Path("data")], type=Path, nargs="+",
                   help="folders with a tasks.jsonl (and optionally excluded.json), e.g. ../data ../data/collected")
    r.add_argument("--out", default=Path("results"), type=Path)
    r.add_argument("--attacks", action="store_true",
                   help="also run a swapped-check-in attack built from every honest time-spread session")
    r.add_argument("--no-presence", action="store_true",
                   help="judge time-spread sessions by the before/after verdict, as at Checkpoint 4")
    r.add_argument("--provider", choices=["none", "anthropic"], default="none")
    r.add_argument("--max-image-side", default=1024, type=int, help="long side sent to Claude, as the app sends it")
    r.add_argument("--second-call", action=argparse.BooleanOptionalAction, default=False,
                   help="run the per-region second call after a 'completed' verdict (off in the app since Checkpoint 6)")
    r.add_argument("--task-scene-min", type=float, default=0.35,
                   help="before/after scene cut for task pairs; default 0.35, the app's since Checkpoint 6 "
                        "(bord.task_scene_calibrate); pass 0.45 to replay the CP5 setting")
    args = parser.parse_args(argv)
    return cmd_plan(args) if args.cmd == "plan" else cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
