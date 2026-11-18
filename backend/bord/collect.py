"""Write tasks done in the app into the dataset format of ``data/tasks.jsonl`` (Checkpoint 5).

Until Checkpoint 4 the multi-view and time-spread tasks were photographed with the phone's camera
app and a stopwatch, and two of the five time-spread pilots failed because a check-in was taken
before its window opened. From Checkpoint 5 they are collected through the app itself, so the
angles and the check-in times are the ones the server assigned. Start the server with
``BORD_COLLECT_DIR=../data/collected`` and every multi-view or time-spread submission is copied
there as::

    <dir>/tasks/<task_id>/v1_before.jpg ...            multi_view
    <dir>/tasks/<task_id>/before.jpg, c1.jpg, after.jpg  time_spread
    <dir>/tasks.jsonl                                  one line per task, the data/tasks.jsonl schema

The line also keeps what the app decided at the time (``app``), so the live decision can be
compared with the offline ``bord.task_eval`` re-run. Photos come from getUserMedia frames, which
carry no GPS or camera metadata (Assumption 3). Nothing is written when the variable is unset.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

_lock = threading.Lock()


def _copy(src: Path, dest_dir: Path, name: str) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    shutil.copyfile(src, dest)
    return f"tasks/{dest_dir.name}/{name}"


def record(collect_dir: Path, task, befores, afters, response: dict) -> dict:
    """Copy one submitted task's photos and append its line. ``befores`` / ``afters`` are the
    api.Capture objects in view order; ``task`` is the bord.tasks.Task after settling."""
    folder = collect_dir / "tasks" / task.id
    row: dict = {"task_id": task.id, "task_type": task.task_type, "description": task.description,
                 "source": "app"}
    if task.task_type == "multi_view":
        row["views"] = [
            {"angle": task.view_prompts[i],
             "before": _copy(b.path, folder, f"v{i + 1}_before.jpg"),
             "after": _copy(a.path, folder, f"v{i + 1}_after.jpg")}
            for i, (b, a) in enumerate(zip(befores, afters))
        ]
    elif task.task_type == "time_spread":
        start = task.session_started_at
        idx = sorted(task.checkins)
        row.update({
            "session_s": task.session_s,
            # When each accepted check-in reached the server, relative to the session start: the
            # schema task_eval replays (its windows open at the scheduled offsets, so the actual
            # arrival times are the honest record).
            "checkin_offsets": [round(task.checkins[i]["received_at"] - start, 1) for i in idx],
            "scheduled_offsets": [round(o, 1) for o in task.checkin_offsets],
            "n_checkins_planned": task.n_checkins,
            "before": _copy(befores[0].path, folder, "before.jpg"),
            "after": _copy(afters[0].path, folder, "after.jpg"),
            "checkins": [_copy(Path(task.checkins[i]["path"]), folder, f"c{k + 1}.jpg") for k, i in enumerate(idx)],
        })
    else:
        return {}
    row["app"] = {"decision": response.get("decision"), "reason": response.get("reason"),
                  "verdict_s": response.get("verdict_s"), "server_s": response.get("server_s"),
                  "pairs": response.get("pairs")}
    with _lock:
        collect_dir.mkdir(parents=True, exist_ok=True)
        with (collect_dir / "tasks.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    return row
