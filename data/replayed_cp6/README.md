# Multi-view tasks replayed (Checkpoint 6)

The 10 multi-view tasks of 2026-12-10 were captured in the app with the Checkpoint 6 settings
(1024 px, second call off, task scene cut 0.35), but the server was started without
`BORD_COLLECT_DIR`, so their live decisions were not saved. Their 40 photos (stamped, 1024 px) were
recovered from the server's upload folder and grouped by capture time (each task: BEFORE view 1,
BEFORE view 2, AFTER view 1, AFTER view 2; the gaps between tasks are minutes). `app.reported_on_phone`
is what the phone showed: all released except mvr06. They are judged with `bord.task_eval run`,
the same pipeline and settings, and the replay is compared with the phone.
