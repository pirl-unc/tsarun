"""Live execution monitor, JSONL event log, atomic status snapshots, and self-contained HTML dashboard.

Inspired by ``magnetar/dashboard.py`` and ``magnetar/operations.py``:
- Crash-safe append-only ``events.jsonl``
- Atomic ``status.json`` snapshot updated on every step transition and heartbeat
- Self-contained zero-dependency ``dashboard.html`` (KPI cards, budget meter, wave progress,
  live Gantt timeline, failure alert banner, per-step telemetry & log tails, decision trace)
- Optional local HTTP live server (``tsarun monitor <out_dir> --serve``)
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .planner import ExecutionPlan
from .schedule import ComputeSchedule

_STYLE = """
*{box-sizing:border-box}
body{--ink:#183c56;--muted:#486376;--line:#d4e2ec;--blue:#eaf3f9;--panel:#f7fafc;
 --teal:#107369;--rust:#9c4515;--amber:#9a6700;--live:#135c99;
 margin:0;color:var(--ink);background:#fff;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
 font-variant-numeric:tabular-nums;border-top:5px solid var(--teal)}
main{max-width:1440px;margin:auto;padding:1.4rem 3% 3.5rem}
header,h2{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;flex-wrap:wrap}
h1,h2{margin:0;letter-spacing:-.02em}
h1{font-size:1.6rem}h2{font-size:1.2rem;margin:1.6rem 0 .7rem}
.meta{color:var(--muted);margin:.3rem 0 1.1rem;display:flex;gap:.8rem;flex-wrap:wrap;align-items:center}
.pill{display:inline-flex;align-items:center;gap:.35rem;padding:.18rem .6rem;border-radius:999px;font-size:.8rem;font-weight:700}
.pill.ok{background:#e4f4f1;color:var(--teal)}.pill.live{background:#dcebfa;color:var(--live)}
.pill.issue{background:#fcebe2;color:var(--rust)}.pill.warn{background:#fff3d6;color:var(--amber)}
.card{margin:.9rem 0 1.3rem;padding:1rem 1.15rem;border:1px solid var(--line);border-radius:8px;background:var(--panel)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:.7rem;margin:.7rem 0 .2rem}
.kpi{background:#fff;border:1px solid var(--line);border-radius:6px;padding:.55rem .75rem}
.kpi-label{font-size:.74rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.kpi-val{font-size:1.1rem;font-weight:700;margin-top:.12rem}
.pbar{width:100%;height:.75rem;background:#dde8f0;border-radius:999px;overflow:hidden}
.pfill{height:100%;background:var(--teal);border-radius:999px}
.pfill.live{background:repeating-linear-gradient(120deg,#135c99 0 8px,#2f7bb8 8px 14px)}
.pfill.issue{background:var(--rust)}
.alerts{margin:1rem 0;padding:.75rem 1rem;border-left:4px solid var(--rust);background:#fdf5ef;border-radius:4px}
.alerts h2{margin:0 0 .35rem;font-size:1rem;color:var(--rust)}
table{width:100%;border-collapse:collapse;text-align:left;font-size:.88rem}
th,td{padding:.55rem .65rem;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
thead th{background:var(--blue);font-weight:600}
.ok{color:var(--teal);font-weight:600}.live{color:var(--live);font-weight:600}
.issue{color:var(--rust);font-weight:600}.warn{color:var(--amber);font-weight:600}.muted{color:var(--muted)}
.track{height:.72rem;background:#e8f0f6;border-radius:3px;position:relative;min-width:140px}
.bar{position:absolute;height:.72rem;border-radius:3px;min-width:3px;background:var(--teal)}
.bar.live{background:var(--live)}.bar.issue{background:var(--rust)}.bar.warn{background:var(--amber)}.bar.muted{background:#a5b8c8}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.84em}
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = max(0, round(float(seconds)))
    h, rem = divmod(s, 3600)
    m, sc = divmod(rem, 60)
    return f"{h}:{m:02d}:{sc:02d}"


def _tone(state: str) -> str:
    if state in {"running", "preflight"}:
        return "live"
    if state in {"succeeded", "cached", "completed", "done"}:
        return "ok"
    if state in {"failed", "blocked", "partial_failure"}:
        return "issue"
    if state in {"skipped", "pending", "planned"}:
        return "muted"
    return "warn"


def render_dashboard_html(status: Mapping[str, Any]) -> str:
    """Render a self-contained HTML live monitoring console from ``status.json``."""
    overall = str(status.get("state") or "planned")
    is_live = overall in {"running", "preflight"}
    refresh_tag = '<meta http-equiv="refresh" content="3">' if is_live else ""
    sample_id = str(status.get("sample_id") or "")
    exp_name = str(status.get("experiment_name") or "")
    pct = float(status.get("percent_complete") or 0.0)
    elapsed_s = float(status.get("elapsed_s") or 0.0)
    eta_s = status.get("eta_s")
    budget = status.get("budget") or {}
    actual_usd = float(budget.get("actual_usd") or 0.0)
    est_usd = float(budget.get("estimated_usd") or 0.0)
    cap_usd = budget.get("budget_usd")
    counts = status.get("counts") or {}
    steps = status.get("steps") or []
    events = (status.get("recent_events") or [])[-30:]

    failures = [s for s in steps if s.get("state") in {"failed", "blocked"}]
    alert_html = ""
    if failures:
        li = "".join(
            f"<li><code>{escape(str(s['step_id']))}</code> ({escape(str(s['state']))}): "
            f"{escape(str(s.get('message') or 'see logs'))}</li>"
            for s in failures
        )
        alert_html = f'<div class="alerts"><h2>Failures &amp; Blocked Steps ({len(failures)})</h2><ul>{li}</ul></div>'

    max_end = max(
        [elapsed_s, float(status.get("scheduled_wall_clock_s") or 1.0)]
        + [float(s.get("end_s") or s.get("scheduled_end_s") or 0.0) for s in steps]
    )
    max_end = max(max_end, 1.0)

    step_rows: list[str] = []
    for s in steps:
        st = str(s.get("state") or "pending")
        tone = _tone(st)
        start = s.get("start_s")
        end = s.get("end_s")
        if start is None:
            left_pct = float(s.get("scheduled_start_s") or 0.0) / max_end * 100.0
            width_pct = max(1.0, float(s.get("estimated_duration_s") or 1.0) / max_end * 100.0)
            bar_cls = "muted"
        else:
            stop = float(end) if end is not None else elapsed_s
            left_pct = float(start) / max_end * 100.0
            width_pct = max(1.2, (stop - float(start)) / max_end * 100.0)
            bar_cls = tone
        rss = s.get("peak_rss_mb")
        rss_txt = f"{rss:.0f} MB" if isinstance(rss, (int, float)) and rss > 0 else "-"
        dur_txt = _fmt_dur(s.get("duration_s")) if s.get("duration_s") is not None else f"est {_fmt_dur(s.get('estimated_duration_s'))}"
        tail = str(s.get("last_log_line") or s.get("message") or "")
        step_rows.append(
            "<tr>"
            f"<td>{escape(str(s.get('wave', '-')))}</td>"
            f"<td><code>{escape(str(s['step_id']))}</code><br><small class=\"muted\">{escape(str(s.get('display_name', '')))} [{escape(str(s.get('engine', '')))}]</small></td>"
            f"<td><span class=\"{tone}\">{escape(st)}</span></td>"
            f"<td>{escape(dur_txt)}</td>"
            f"<td>{escape(rss_txt)}</td>"
            f'<td><div class="track"><div class="bar {bar_cls}" style="left:{left_pct:.1f}%;width:{min(100.0 - left_pct, width_pct):.1f}%"></div></div></td>'
            f"<td><code>{escape(tail[:140])}</code></td>"
            "</tr>"
        )

    event_rows = "".join(
        "<tr>"
        f"<td><code>{escape(str(ev.get('at', '')))}</code></td>"
        f"<td><code>{escape(str(ev.get('step_id') or 'driver'))}</code></td>"
        f"<td><span class=\"{_tone(str(ev.get('state', '')))}\">{escape(str(ev.get('state', '')))}</span></td>"
        f"<td>{escape(str(ev.get('message') or ''))}</td>"
        "</tr>"
        for ev in reversed(events)
    )

    pfill_cls = "issue" if counts.get("failed", 0) > 0 else ("live" if is_live else "")
    budget_txt = f"${actual_usd:.2f} / ${cap_usd:.2f}" if cap_usd is not None else f"${actual_usd:.2f} (est ${est_usd:.2f})"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
{refresh_tag}
<title>tsarun monitor — {escape(sample_id)} ({escape(exp_name)})</title>
<style>{_STYLE}</style>
</head>
<body>
<main>
<header>
  <h1>tsarun Live Console — {escape(sample_id)} <small>({escape(exp_name)})</small></h1>
  <span class="pill {_tone(overall)}">{escape(overall.upper())}</span>
</header>
<div class="meta">
  <span>Updated: <code>{escape(str(status.get("updated_at") or "-"))}</code></span>
  <span>Target: <code>{escape(str(status.get("target") or "local"))}</code></span>
  <span>Parallelism: <code>{escape(str(status.get("max_parallel") or 1))}</code></span>
  <span>Output: <code>{escape(str(status.get("out_dir") or ""))}</code></span>
</div>

<div class="card">
  <div style="display:flex;justify-content:space-between;margin-bottom:.4rem">
    <strong>DAG Progress ({counts.get("done", 0)}/{counts.get("total", len(steps))} steps finished)</strong>
    <strong>{pct:.1f}%</strong>
  </div>
  <div class="pbar"><div class="pfill {pfill_cls}" style="width:{min(100.0, max(0.0, pct)):.1f}%"></div></div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-label">Elapsed</div><div class="kpi-val">{_fmt_dur(elapsed_s)}</div></div>
    <div class="kpi"><div class="kpi-label">Est. Remaining</div><div class="kpi-val">{_fmt_dur(eta_s)}</div></div>
    <div class="kpi"><div class="kpi-label">Succeeded / Cached</div><div class="kpi-val ok">{counts.get("succeeded", 0)} / {counts.get("cached", 0)}</div></div>
    <div class="kpi"><div class="kpi-label">Running / Pending</div><div class="kpi-val live">{counts.get("running", 0)} / {counts.get("pending", 0)}</div></div>
    <div class="kpi"><div class="kpi-label">Failed / Blocked</div><div class="kpi-val {'issue' if (counts.get('failed', 0) + counts.get('blocked', 0)) else 'ok'}">{counts.get("failed", 0)} / {counts.get("blocked", 0)}</div></div>
    <div class="kpi"><div class="kpi-label">Spend / Budget</div><div class="kpi-val">{escape(budget_txt)}</div></div>
  </div>
</div>

{alert_html}

<h2>Wave &amp; Step Timeline</h2>
<table>
  <thead><tr><th>Wave</th><th>Step</th><th>State</th><th>Duration</th><th>Peak RSS</th><th>Timeline</th><th>Last Log / Detail</th></tr></thead>
  <tbody>{"".join(step_rows)}</tbody>
</table>

<h2>Recent Events</h2>
<table>
  <thead><tr><th>UTC Time</th><th>Step</th><th>State</th><th>Detail</th></tr></thead>
  <tbody>{event_rows}</tbody>
</table>
</main>
</body>
</html>
"""


class RunMonitor:
    """Thread-safe live monitor writing ``events.jsonl``, ``status.json``, ``dashboard.html``, and terminal lines."""

    def __init__(
        self,
        plan: ExecutionPlan,
        schedule: ComputeSchedule,
        out_dir: Path,
        *,
        quiet: bool = False,
    ) -> None:
        self.plan = plan
        self.schedule = schedule
        self.out_dir = out_dir
        self.quiet = quiet
        self.events_path = out_dir / "events.jsonl"
        self.status_path = out_dir / "status.json"
        self.dashboard_path = out_dir / "dashboard.html"
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._overall_state = "planned"
        self._recent_events: list[dict[str, Any]] = []

        sched_map = schedule.step_map()
        self._steps: dict[str, dict[str, Any]] = {}
        for step in plan.topological_steps():
            sc = sched_map[step.step_id]
            self._steps[step.step_id] = {
                "step_id": step.step_id,
                "stage": step.stage,
                "pipeline_id": step.pipeline_id,
                "display_name": step.display_name,
                "engine": step.engine,
                "wave": sc.wave,
                "state": "pending",
                "returncode": None,
                "start_s": None,
                "end_s": None,
                "duration_s": None,
                "estimated_duration_s": sc.estimated_duration_s,
                "scheduled_start_s": sc.scheduled_start_s,
                "scheduled_end_s": sc.scheduled_end_s,
                "hourly_usd": sc.hourly_usd,
                "actual_usd": 0.0,
                "peak_rss_mb": None,
                "message": "",
                "last_log_line": "",
                "stdout_log": str(out_dir / "logs" / f"{step.step_id}.stdout.log"),
                "stderr_log": str(out_dir / "logs" / f"{step.step_id}.stderr.log"),
            }

    def _elapsed(self) -> float:
        return round(max(0.0, time.monotonic() - self._t0), 3)

    def _emit_terminal(self, msg: str) -> None:
        if not self.quiet:
            print(msg, file=sys.stderr, flush=True)

    def _snapshot_locked(self) -> dict[str, Any]:
        elapsed = self._elapsed()
        rows = list(self._steps.values())
        counts = {
            "total": len(rows),
            "pending": sum(1 for r in rows if r["state"] == "pending"),
            "running": sum(1 for r in rows if r["state"] == "running"),
            "succeeded": sum(1 for r in rows if r["state"] == "succeeded"),
            "cached": sum(1 for r in rows if r["state"] == "cached"),
            "failed": sum(1 for r in rows if r["state"] == "failed"),
            "blocked": sum(1 for r in rows if r["state"] == "blocked"),
        }
        counts["done"] = counts["succeeded"] + counts["cached"] + counts["failed"] + counts["blocked"]
        pct = round(100.0 * counts["done"] / max(1, counts["total"]), 1)

        # Estimate remaining time along remaining waves
        rem_by_wave: dict[int, float] = {}
        for r in rows:
            if r["state"] in {"succeeded", "cached", "failed", "blocked"}:
                continue
            est = float(r["estimated_duration_s"] or 0.0)
            if r["state"] == "running" and r["start_s"] is not None:
                rem = max(0.0, est - (elapsed - float(r["start_s"])))
            else:
                rem = est
            w = int(r["wave"])
            rem_by_wave[w] = max(rem_by_wave.get(w, 0.0), rem)
        eta_s = 0.0 if self._overall_state not in {"running", "preflight"} else round(sum(rem_by_wave.values()), 1)

        actual_usd = round(sum(float(r["actual_usd"] or 0.0) for r in rows), 4)
        return {
            "schema": "tsarun.status.v1",
            "sample_id": self.plan.sample_id,
            "experiment_name": self.plan.experiment_name,
            "out_dir": str(self.out_dir),
            "target": self.schedule.target,
            "max_parallel": self.schedule.max_parallel,
            "state": self._overall_state,
            "updated_at": _utc_now_iso(),
            "elapsed_s": elapsed,
            "eta_s": eta_s,
            "scheduled_wall_clock_s": self.schedule.scheduled_wall_clock_s,
            "percent_complete": pct,
            "counts": counts,
            "budget": {
                "estimated_usd": self.schedule.budget.estimated_usd,
                "actual_usd": actual_usd,
                "budget_usd": self.schedule.budget.budget_usd,
                "over_budget": (
                    self.schedule.budget.budget_usd is not None and actual_usd > self.schedule.budget.budget_usd
                ),
            },
            "steps": rows,
            "recent_events": self._recent_events[-50:],
        }

    def _flush_locked(self, event: dict[str, Any] | None = None) -> dict[str, Any]:
        snap = self._snapshot_locked()
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if event is not None:
                self._recent_events.append(event)
                with self.events_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")
            snap = self._snapshot_locked()
            tmp_status = self.status_path.with_suffix(".json.tmp")
            try:
                tmp_status.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_status, self.status_path)
            except OSError:
                tmp_status.unlink(missing_ok=True)
            tmp_html = self.dashboard_path.with_suffix(".html.tmp")
            try:
                tmp_html.write_text(render_dashboard_html(snap), encoding="utf-8")
                os.replace(tmp_html, self.dashboard_path)
            except OSError:
                tmp_html.unlink(missing_ok=True)
        except OSError:
            pass
        return snap

    def start_run(self, message: str = "Starting execution") -> dict[str, Any]:
        with self._lock:
            self._overall_state = "running"
            ev = {"at": _utc_now_iso(), "elapsed_s": self._elapsed(), "step_id": None, "state": "running", "message": message}
            snap = self._flush_locked(ev)
        self._emit_terminal(f"[tsarun {_fmt_dur(0)}] START {self.plan.sample_id} ({len(self._steps)} steps, {len(self.schedule.waves)} waves)")
        return snap

    def update_step(
        self,
        step_id: str,
        state: str,
        *,
        returncode: int | None = None,
        duration_s: float | None = None,
        peak_rss_mb: float | None = None,
        message: str = "",
        last_log_line: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            row = self._steps[step_id]
            prev_state = row["state"]
            prev_line = row["last_log_line"]
            now_el = self._elapsed()
            row["state"] = state
            if state == "running" and row["start_s"] is None:
                row["start_s"] = now_el
            if state in {"succeeded", "cached", "failed", "blocked"}:
                if row["start_s"] is None:
                    row["start_s"] = now_el
                row["end_s"] = now_el
                if duration_s is not None:
                    row["duration_s"] = round(duration_s, 3)
                else:
                    row["duration_s"] = round(max(0.0, now_el - float(row["start_s"])), 3)
                row["actual_usd"] = round(float(row["hourly_usd"]) * (float(row["duration_s"]) / 3600.0), 4)
            if returncode is not None:
                row["returncode"] = returncode
            if peak_rss_mb is not None:
                row["peak_rss_mb"] = round(peak_rss_mb, 1)
            if message:
                row["message"] = message
            if last_log_line:
                row["last_log_line"] = last_log_line

            state_changed = (state != prev_state) or (bool(message) and state != "running")
            log_changed = bool(last_log_line) and last_log_line != prev_line
            ev = (
                {
                    "at": _utc_now_iso(),
                    "elapsed_s": now_el,
                    "step_id": step_id,
                    "wave": row["wave"],
                    "state": state,
                    "returncode": returncode,
                    "duration_s": row["duration_s"],
                    "message": message or last_log_line,
                }
                if (state_changed or log_changed)
                else None
            )
            snap = self._flush_locked(ev)
            done = snap["counts"]["done"]
            total = snap["counts"]["total"]
        if state_changed or log_changed:
            dur_tag = f" ({row['duration_s']:.1f}s)" if row["duration_s"] is not None else ""
            detail = message or (last_log_line if log_changed else "")
            msg_tag = f" — {detail[:120]}" if detail else ""
            self._emit_terminal(
                f"[tsarun {_fmt_dur(now_el)} | {done}/{total}] W{row['wave']} {step_id}: {state.upper()}{dur_tag}{msg_tag}"
            )
        return snap

    def finish_run(self) -> dict[str, Any]:
        with self._lock:
            states = [r["state"] for r in self._steps.values()]
            if any(s == "failed" for s in states):
                if any(s in {"succeeded", "cached"} for s in states):
                    self._overall_state = "partial_failure"
                else:
                    self._overall_state = "failed"
            else:
                self._overall_state = "completed"
            now_el = self._elapsed()
            ev = {
                "at": _utc_now_iso(),
                "elapsed_s": now_el,
                "step_id": None,
                "state": self._overall_state,
                "message": f"Finished in {now_el:.1f}s",
            }
            snap = self._flush_locked(ev)
        self._emit_terminal(
            f"[tsarun {_fmt_dur(now_el)}] DONE status={self._overall_state.upper()} "
            f"(ok={snap['counts']['succeeded']}, cached={snap['counts']['cached']}, "
            f"failed={snap['counts']['failed']}, blocked={snap['counts']['blocked']})"
        )
        return snap

    def write_initial_planned(self) -> dict[str, Any]:
        with self._lock:
            return self._flush_locked(None)


def serve_dashboard(out_dir: str | Path, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve ``dashboard.html`` and ``status.json`` live over HTTP until interrupted."""
    root = Path(out_dir)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html", "/dashboard.html"}:
                p = root / "dashboard.html"
                if not p.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "dashboard.html not found")
                    return
                body = p.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/status.json":
                p = root / "status.json"
                if not p.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "status.json not found")
                    return
                body = p.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"Serving tsarun live monitor for {root} at http://{host}:{port}/ (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
