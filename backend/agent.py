"""The agent session: a single autonomous observe -> think -> act loop, with a
human takeover toggle (Cloudflare / CAPTCHA / manual steps).

State machine:  idle -> running <-> paused -> done | error

The takeover toggle is an asyncio.Event `ai_enabled`:
  set()    = AI active  (loop runs)
  clear()  = manual mode (loop blocks at the top of the next step; the human
             drives the headed Chromium window directly, then resumes)

Only ONE task runs at a time — this is a personal, single-browser tool.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import re
import time

import config
import exporter
import llm
import vision
from browser import Browser
from memory import store

log = logging.getLogger(__name__)


def _fmt_action(d: dict, obs: dict | None = None) -> str:
    a = d.get("action")

    def _lbl(idx) -> str:
        # Resolve an element index to its label from THIS step's observation, so a
        # logged action reads "click [5] \"Search\"" not a bare "click [5]". The
        # bracketed index goes stale next step (the list is rebuilt every observe),
        # so the label is what keeps the history line meaningful for self-checking.
        if not obs:
            return ""
        for e in obs.get("elements", []):
            if e.get("index") == idx:
                return (e.get("label") or "").strip()[:60]
        return ""

    if a == "navigate":
        return f"navigate → {d.get('url')}"
    if a == "click":
        lbl = _lbl(d.get("index"))
        return f"click [{d.get('index')}]" + (f' "{lbl}"' if lbl else "")
    if a == "type":
        lbl = _lbl(d.get("index"))
        tgt = f"[{d.get('index')}]" + (f' "{lbl}"' if lbl else "")
        return f'type {tgt} "{d.get("text", "")}"' + (" + Enter" if d.get("submit") else "")
    if a == "fill_form":
        n = len(d.get("fields") or [])
        return f"fill_form {n} field(s)" + (" + submit" if d.get("submit") else "")
    if a == "select_option":
        return f'select [{d.get("index")}] = "{d.get("value", "")}"'
    if a == "pick_date":
        return f'pick_date [{d.get("index")}] = {d.get("date", "")}'
    if a == "wait_for":
        return f'wait_for: {d.get("text", d.get("seconds", ""))}'
    if a == "scroll":
        return f"scroll {d.get('direction', 'down')}"
    if a == "wait":
        return f"wait {d.get('seconds')}s"
    if a == "go_back":
        return "go back"
    if a == "request_manual":
        return f"request manual: {d.get('reason', '')}"
    if a == "record_rows":
        return f"record {len(d.get('rows') or [])} row(s)"
    if a == "export":
        return f"export {d.get('format', 'xlsx')}: {d.get('filename', 'export')}"
    if a == "write_doc":
        return f"write_doc: {d.get('filename', 'document')} ({d.get('title', '')})"
    if a == "screenshot":
        if d.get("index") is not None:
            return f"screenshot element [{d.get('index')}]"
        return "screenshot (full page)" if d.get("full") else "screenshot (view)"
    if a == "look":
        return f"look: {d.get('question', '')}"
    if a == "locate":
        return f"locate: {d.get('intent', d.get('question', ''))}"
    if a == "processed":
        return f"processed: {d.get('item', '')}"
    if a == "note":
        return f"note: {d.get('text', '')}"
    if a == "read_page":
        return "read_page (baca seluruh halaman)"
    if a == "done":
        return f"done: {d.get('answer', '')}"
    return str(a)


class AgentSession:
    def __init__(self) -> None:
        self.browser = Browser()
        self.state = "idle"  # idle | running | paused | done | error
        self.task = ""
        self.step = 0
        self.logs: list[dict] = []
        self.result = ""
        self.last_url = ""
        self.last_title = ""
        self.ai_enabled: asyncio.Event | None = None
        self._stop = False
        self._runner: asyncio.Task | None = None
        self._safety_ack = False  # set when a sensitive action was already flagged
        # Data the agent collects during a run, for CSV/XLSX export.
        self.data_rows: list[dict] = []
        self.data_columns: list[str] = []
        self._row_seen: set = set()  # row signatures, for dedupe across scrolls
        # Progress tracker: short descriptions of repeatable units already finished
        # (e.g. "shared X's post"), fed back to the brain so it never repeats one.
        self.done_items: list[str] = []
        # Site playbooks (AWM-lite): recipes distilled from previous SUCCESSFUL runs on
        # this domain, loaded at start — the "already knows the site" memory.
        self.playbooks: list[dict] = []
        # Full-page text from the last read_page, fed to decide as PAGE CONTENT until
        # the page's URL changes (then it's stale and cleared).
        self.last_read = ""
        # Element keys of the previous observation (same URL) — for •new markers.
        self._prev_el_keys: set | None = None
        # Page-state trace: digests of the last ~6 observations (url+content+scroll) and
        # what each action DID to the page ("click [47] → halaman TIDAK berubah"). This is
        # the "remember the last 4-5 frames/HTMLs" memory, kept as cheap digests instead
        # of raw screenshots/HTML: the brain sees its recent trajectory every step, and a
        # deterministic stuck-detector fires when the page stays identical across actions.
        self.page_trace: list[str] = []
        self._prev_fp: tuple | None = None
        self._last_touch_action = ""
        self._stuck_steps = 0
        # Working notes (scratchpad): durable TEXT the agent distilled from what it saw
        # — post contents, image descriptions, structures. Element indices go stale
        # after every act, but MEANING doesn't; this is what lets it write a SPECIFIC
        # comment about a post it read two steps ago. Bounded; fed into every decide.
        self.notes: list[str] = []
        self.last_export: dict | None = None
        self.shots: list[dict] = []  # saved screenshots ({filename, url})
        # Short-term memory: tasks done earlier in this thread_id (cross-task context).
        self.thread_id = ""
        self.thread_memory: list[dict] = []
        self.thread_count = 0
        self.unlimited = False  # ignore the MAX_STEPS cap for this run
        self.smart = True       # LLM thinking ON (smarter, slower)
        self.plan = ""          # strategic checklist from the Planner agent (smart mode)
        # Vision ("eyes"): let the text model call `look` to SEE the page via the VL
        # model. last_vision holds the most recent observation, tagged with its step
        # so decide() only feeds it forward while it's still fresh (and it's cleared
        # the moment an action changes the page, since its numbered refs go stale).
        # When ON, auto-look is coupled to the reasoning mode (see _needs_auto_look):
        # thinking OFF → look EVERY step (the eyes stand in for the missing brain);
        # thinking ON → look ON DEMAND only (sparse elements, a prior error, truncated
        # content). The model can still call `look` itself either way. last_vision
        # holds that observation; it's cleared after each act.
        self.vision = True
        self.last_vision = ""
        self._vision_step = -10
        # Circuit breaker: if the VL endpoint fails repeatedly, stop calling it for the
        # rest of the run so a dead endpoint doesn't add a timeout to every step.
        self._vision_fails = 0
        # No-progress guard: the direction of the last scroll that hit the end (page
        # didn't move). A repeat scroll the SAME way is short-circuited (see _loop).
        self._scroll_stuck_dir: str | None = None
        self._scroll_skips = 0  # consecutive stuck-scroll skips (guard escapes after 2)
        self._dupe_records = 0  # consecutive record_rows batches that were ALL dupes
        # No-progress guard for clicks: the index of the last click that changed nothing.
        # A repeat click on the SAME index is intercepted — force the eyes + a nudge —
        # instead of re-firing a click that already did nothing (the classic stuck loop).
        self._click_noeffect_idx: int | None = None
        # How many times the pre-done verifier has rejected a 'done' this run. Capped so
        # a stubborn verifier can never trap the agent (the 3rd done goes through).
        self._done_rejections = 0

    # Sensitive actions we never auto-confirm — pause for a human first. The
    # phrase list covers English and Indonesian site labels to keep it useful on
    # local e-commerce; on resume the action is let through once (see _loop).
    _DANGER_RE = re.compile(
        r"(buy now|place order|pay now|complete (purchase|order)|confirm (payment|order|purchase)"
        r"|checkout|proceed to pay|subscribe|delete account|close account|deactivate|confirm delete"
        r"|bayar sekarang|beli sekarang|pesan sekarang|konfirmasi (pembayaran|pesanan)|hapus akun"
        r"|berlangganan)",
        re.IGNORECASE,
    )

    # The AI may only screenshot when the task explicitly asks for it — otherwise
    # the screenshot action is rejected (see _loop). EN + ID terms.
    _SCREENSHOT_RE = re.compile(
        r"screenshot|screen ?shot|screen ?capture|screen ?grab|snapshot|capture|"
        r"tangkap(?:an)? layar|potret layar|cuplikan layar|ss layar",
        re.IGNORECASE,
    )

    def _wants_screenshot(self) -> bool:
        return bool(self._SCREENSHOT_RE.search(self.task or ""))

    def _is_dangerous(self, decision: dict, obs: dict) -> bool:
        """True if a click/type targets an element whose label looks like a
        payment / purchase / account-deletion control."""
        if decision.get("action") not in ("click", "type"):
            return False
        idx = decision.get("index")
        for e in obs.get("elements", []):
            if e.get("index") == idx:
                return bool(self._DANGER_RE.search(e.get("label", "") or ""))
        return False

    def _export(self, filename: str, fmt: str, columns=None) -> dict:
        ref = exporter.write_table(
            self.data_rows, filename, fmt, columns or self.data_columns or None
        )
        self.last_export = ref
        return ref

    @staticmethod
    def _resolve_refs(row: dict, obs: dict) -> dict:
        """Resolve {"href_of": <element index>} values to that element's EXACT full
        href from the observation — so link columns get the real URL, no copy/
        truncation errors and no grabbing the wrong (visible-text) link."""
        by_idx = {e.get("index"): e for e in obs.get("elements", [])}
        out = {}
        for k, v in row.items():
            if isinstance(v, dict) and "href_of" in v:
                e = by_idx.get(v.get("href_of"))
                out[k] = (e.get("href") or "") if e else ""
            else:
                out[k] = v
        return out

    async def _resolve_shots(self, row: dict, obs: dict) -> dict:
        """Resolve {"shot_of": N} cells into a SAVED SCREENSHOT of element N — the
        "image column is a picture, not a URL" case (e.g. a product photo the user
        wants captured). Screenshots element N as PNG, writes it to output/, and
        replaces the cell with the file's /output/ URL: CSV shows the path, XLSX
        embeds the actual image (see exporter.write_table). Best-effort — a capture
        that fails leaves the cell empty rather than dropping the whole row.

        Async + page-touching, so it runs in the loop (not the sync _resolve_refs),
        and only on rows already confirmed NEW so we never screenshot a duplicate."""
        out = {}
        for k, v in row.items():
            if isinstance(v, dict) and "shot_of" in v:
                idx = v.get("shot_of")
                try:
                    # min 80x80 → if the model picked a tiny icon, capture() climbs to
                    # the nearest product-card-sized ancestor instead of a blank thumb.
                    png = await self.browser.capture(index=idx, min_w=80, min_h=80)
                    ref = exporter.save_image(png, f"img_{idx}")
                    out[k] = ref["url"]
                except Exception as e:  # noqa: BLE001 — bad index / detached node
                    self._log("error", f"shot_of [{idx}] failed: {e}")
                    out[k] = ""
            else:
                out[k] = v
        return out

    def _remember(self) -> None:
        """Persist this finished task + its result into the thread's memory."""
        if self.thread_id and self.result:
            store.append(self.thread_id, self.task, self.result)
            self.thread_memory.append({"task": self.task, "result": self.result, "ts": time.time()})
            self.thread_count = len(self.thread_memory)

    def _save_pending(self, fmt: str = "csv") -> None:
        """Write collected rows on any terminal path (done / stop / step-limit) so
        a run never loses data it already gathered."""
        if self.data_rows and not self.last_export:
            try:
                ref = self._export("export", fmt)
                self._log("file", f"auto-exported {ref['rows']} row(s) → {ref['filename']}")
            except Exception as e:  # noqa: BLE001
                self._log("error", f"auto-export failed: {e}")

    def export_now(self, fmt: str = "csv") -> dict | None:
        """Manual export, triggered from the panel. Works regardless of run state
        (idle / paused / stopped) as long as rows were collected."""
        if not self.data_rows:
            return None
        ref = self._export("export", fmt)
        self._log("file", f"exported {ref['rows']} row(s) → {ref['filename']}")
        return ref

    # ---- logging -------------------------------------------------------------
    def _log(self, kind: str, text: str, **extra) -> None:
        entry = {"ts": time.time(), "step": self.step, "kind": kind, "text": text}
        entry.update(extra)
        self.logs.append(entry)
        self.logs = self.logs[-300:]
        log.info("[%s] %s", kind, text)

    # ---- lifecycle -----------------------------------------------------------
    async def start(self, task: str, start_url: str | None = None, thread_id: str | None = None,
                    unlimited: bool = False, scroll_speed: str | None = None,
                    scroll_delay: float | None = None, smart: bool = True,
                    vision_on: bool = True, scroll_distance: int | None = None) -> None:
        if self.state in ("running", "paused"):
            raise RuntimeError("A task is already running. Stop it before starting a new one.")
        # A previous run may still be finishing its terminal step (state already
        # done/error/idle, task not yet awaited). Stop + await it so two _loop()
        # tasks never run concurrently (which would interleave stale element indices).
        if self._runner is not None and not self._runner.done():
            self._stop = True
            if self.ai_enabled:
                self.ai_enabled.set()
            try:
                await self._runner
            except Exception:  # noqa: BLE001
                pass
        self.task = task.strip()
        if not self.task:
            raise RuntimeError("Task is empty.")
        self.step = 0
        self.logs = []
        self.result = ""
        self._stop = False
        self._safety_ack = False
        self.unlimited = bool(unlimited)
        self.smart = bool(smart)
        self.vision = bool(vision_on) and vision.enabled()
        self.last_vision = ""
        self._vision_step = -10
        self._vision_fails = 0
        if scroll_speed in Browser.SCROLL_PROFILES:
            self.browser.scroll_speed = scroll_speed
        if scroll_delay is not None:
            try:
                self.browser.scroll_delay = max(0.0, float(scroll_delay))
            except (TypeError, ValueError):
                pass
        if scroll_distance is not None:
            try:
                self.browser.scroll_distance = max(0, min(int(scroll_distance), 4000))
            except (TypeError, ValueError):
                pass
        self.data_rows = []
        self.data_columns = []
        self._row_seen = set()
        self.done_items = []
        self.notes = []
        self.page_trace = []
        self._prev_fp = None
        self._last_touch_action = ""
        self._stuck_steps = 0
        self.playbooks = []
        self.last_read = ""
        self._prev_el_keys = None
        self.last_export = None
        self.shots = []
        self._scroll_skips = 0
        self._dupe_records = 0
        self._scroll_stuck_dir = None
        self._click_noeffect_idx = None
        self._done_rejections = 0
        # Load short-term memory for this thread (earlier tasks → context).
        self.thread_id = store.norm(thread_id)
        self.thread_memory = store.load(self.thread_id) if self.thread_id else []
        self.thread_count = len(self.thread_memory)
        if self.ai_enabled is None:
            self.ai_enabled = asyncio.Event()
        self.ai_enabled.set()
        self.state = "running"
        self._log("info", f"Task started: {self.task}")
        if self.thread_id:
            self._log("info", f"🧠 Thread '{self.thread_id}': recalling {self.thread_count} earlier task(s).")

        await self.browser.start()
        if start_url:
            self._log("action", f"navigate → {start_url}")
            try:
                await self.browser.goto(start_url)
            except Exception as e:  # noqa: BLE001
                self._log("error", f"Failed to open {start_url}: {e}")

        # SITE PLAYBOOKS — recipes distilled from previous successful runs on this
        # domain (AWM-style). Loaded before planning so the plan is shaped by what
        # already worked here; also fed into every decide.
        self.playbooks = store.load_playbooks(start_url or "") if start_url else []
        if self.playbooks:
            self._log("info", f"📖 Memakai playbook situs ({store.norm_domain(start_url)}) "
                              f"dari {len(self.playbooks)} run sukses sebelumnya.")

        # PLANNER — one strategic plan at the start (smart mode only; fast mode stays
        # quick). The brain carries it as context every step so it keeps the big picture
        # and doesn't wander or stop early on long tasks. Off-thread (blocking HTTP) and
        # best-effort: a failed plan just means the agent runs without one.
        self.plan = ""
        if self.smart:
            self.plan = await asyncio.to_thread(llm.make_plan, self.task, start_url or "", self.playbooks)
            if self.plan:
                self._log("info", "🗺️ Plan:\n" + self.plan)

        self._runner = asyncio.create_task(self._loop())

    # Expand/truncation controls whose presence means the on-screen text the task
    # needs is probably cut off — worth a look to find which NUMBER reveals it.
    _EXPAND_LABELS = (
        "see more", "show more", "read more", "…more", "...more", "more",
        "see full text", "lihat selengkapnya", "selengkapnya", "baca selengkapnya",
        "tampilkan lebih", "lihat lainnya",
    )

    def _needs_auto_look(self, obs: dict) -> bool:
        """Whether to spend an auto vision call THIS step. Vision is the agent's
        eyes, but each call is a whole VL inference (~2-5s on a real page).

        Coupled to the reasoning mode:
          - thinking OFF (smart=False): the cheap no-reason decision leans hard on
            the eyes, so look EVERY step to compensate for the missing brain;
          - thinking ON (smart=True): on-demand only — the reasoning brain doesn't
            need a fresh picture every step, so we look only when the DOM text is
            likely NOT enough on its own:
              1. the element list is near-empty (blank page / canvas / iframe-app /
                 SPA still mounting) — the picture is the only way forward;
              2. the previous act errored — let the eyes help diagnose / recover;
              3. content the task needs is truncated behind an expand control.
        Either way the model keeps the explicit `look` action, so it can still ask
        for eyes whenever the text genuinely isn't enough."""
        if not self.smart:
            return True
        els = obs.get("elements") or []
        if len(els) < 3:
            return True
        last = next((l for l in reversed(self.logs) if l.get("kind") in ("result", "error")), None)
        if last is not None and last.get("kind") == "error":
            return True
        text = (obs.get("text") or "").rstrip()
        if text.endswith("…") or text.endswith("..."):
            return True
        for e in els:
            if (e.get("label") or "").strip().lower() in self._EXPAND_LABELS:
                return True
        return False

    async def _do_look(self, question: str, obs: dict) -> bool:
        """Capture a Set-of-Marks screenshot (numbered overlay) and ask the VL model
        `question`. The answer is stored as last_vision and fed into the next
        decide(). Best-effort — never raises into the loop."""
        if not self.vision:
            return False
        try:
            png = await self.browser.marked_shot()
        except Exception as e:  # noqa: BLE001
            self._log("error", f"vision screenshot failed: {e}")
            return False
        b64 = base64.b64encode(png).decode()
        # vision.look is a blocking HTTP call — run it off the event loop so the live
        # stream and status endpoint stay responsive while the VL model thinks.
        ans = await asyncio.to_thread(
            vision.look, self.task, question, b64, obs.get("elements"), obs.get("url", "")
        )
        # Cap the note before it re-enters the text prompt (every other prompt input
        # is bounded too) so a runaway VL response can't blow up the next call.
        ans = (ans or "").strip()[:config.VISION_MAX_CHARS]
        if ans:
            self._vision_fails = 0
            self.last_vision = ans
            self._vision_step = self.step
            # Keep WHAT the eyes saw as a durable note: the numbered refs go stale
            # after the next act, but the CONTENT (what a post/image is about) doesn't
            # — that's what a specific comment/summary needs steps later.
            self.notes.append(f"(dilihat di step {self.step}) {ans[:180]}")
            self.notes = self.notes[-8:]
            self._log("vision", ans)
            return True
        # No answer (timeout / endpoint down / empty). After a couple in a row, stop
        # calling the VL model for the rest of this run so it can't stall every step.
        self._vision_fails += 1
        if self._vision_fails >= 2:
            self.vision = False
            self._log("error", "👁 vision disabled for this run — the VL endpoint isn't responding. Continuing DOM-only.")
        else:
            self._log("error", "vision returned nothing — proceeding with the DOM text only")
        return False

    async def _loop(self) -> None:
        try:
            # Step window: the agent must NEVER terminate on its own (user rule) — when
            # the window is exhausted it PAUSES for the human instead of auto-stopping.
            # Resume grants a fresh window; Stop ends the run. Unlimited = effectively ∞.
            window = 10 ** 9 if self.unlimited else config.MAX_STEPS
            used = 0
            while True:
                # Manual-mode / pause gate. Loop only blocks here, between steps,
                # so the page is never touched while the human drives it.
                if not self.ai_enabled.is_set():
                    self.state = "paused"
                    await self.browser.clear_overlay()
                    await self.ai_enabled.wait()
                    if self._stop:
                        break
                    self.state = "running"
                    used = 0  # a human resume grants a fresh step window
                    self._log("info", "▶ AI mode resumed.")
                if self._stop:
                    break
                if used >= window:
                    # Window exhausted → hand control to the human, don't self-stop.
                    self._save_pending()  # keep gathered data safe meanwhile
                    self.ai_enabled.clear()
                    self._log("manual", f"⏸ Sudah {window} langkah dan tugas belum selesai — AI dijeda "
                                        "(tidak berhenti sendiri). Klik Resume AI untuk lanjut "
                                        f"{window} langkah lagi, atau Stop untuk mengakhiri.")
                    continue
                used += 1

                self.step += 1
                # Watchdog: if Chromium crashed / got OOM-killed, relaunch it and return
                # to where we were — instead of erroring every step until a manual restart.
                try:
                    if await self.browser.ensure_alive():
                        self._log("info", "🩺 browser had crashed — relaunched it")
                        if self.last_url:
                            try:
                                await self.browser.goto(self.last_url)
                            except Exception:  # noqa: BLE001
                                pass
                except Exception as e:  # noqa: BLE001
                    self._log("error", f"browser recovery failed: {e}")
                obs = await self.browser.observe()
                self.last_url, self.last_title = obs.get("url", ""), obs.get("title", "")

                # ---- page-state memory: digest this frame, judge the last action ----
                fp = (obs.get("url", ""), hash((obs.get("text") or "")[:2000]),
                      int(obs.get("scrollY", 0)) // 80)
                if self._last_touch_action and self._prev_fp is not None:
                    if fp == self._prev_fp:
                        eff = "halaman TIDAK berubah"
                        self._stuck_steps += 1
                    else:
                        parts = []
                        if fp[0] != self._prev_fp[0]:
                            parts.append(f"pindah ke {fp[0][:60]}")
                        if fp[2] != self._prev_fp[2]:
                            parts.append(f"scroll → {obs.get('scrollY', 0)}px")
                        if not parts:
                            parts.append("konten halaman berubah")
                        eff = ", ".join(parts)
                        self._stuck_steps = 0
                    self.page_trace.append(f"{self._last_touch_action} → {eff}")
                    self.page_trace = self.page_trace[-6:]
                    self._last_touch_action = ""
                # •new markers (change observation): flag elements that were NOT in the
                # previous observation of the SAME page — the direct result of the last
                # action (a modal opened, lazy items mounted). New page = skip (all new).
                el_keys = {((e.get("label") or "")[:40], (e.get("href") or "").split("?", 1)[0])
                           for e in obs.get("elements", [])}
                if (self._prev_el_keys is not None and self._prev_fp is not None
                        and fp[0] == self._prev_fp[0]):
                    fresh = 0
                    for e in obs.get("elements", []):
                        k = ((e.get("label") or "")[:40], (e.get("href") or "").split("?", 1)[0])
                        if k not in self._prev_el_keys:
                            e["is_new"] = True
                            fresh += 1
                    if fresh > 40:  # full reflow — marking everything is just noise
                        for e in obs.get("elements", []):
                            e.pop("is_new", None)
                else:
                    self.last_read = ""  # page changed → the read_page content is stale
                self._prev_el_keys = el_keys
                self._prev_fp = fp
                # Stuck for 3+ page-touching actions → force fresh eyes before deciding
                # (fast mode already looks every step), so the next decide can actually
                # SEE what's blocking instead of trying the same thing again.
                if self._stuck_steps >= 3 and self.smart and self.vision:
                    await self._do_look(
                        f"For this task: {self.task}\nThe page has NOT changed for "
                        f"{self._stuck_steps} actions in a row. What is actually on screen — "
                        "is something blocking (modal/overlay/disabled state)? What EXACTLY "
                        "should be done instead (which NUMBER, or a different route)?",
                        obs,
                    )

                # On-demand eyes: only spend a vision call when the DOM text is likely
                # insufficient (sparse/odd element list, the last act errored, or content
                # is truncated behind an expand control) — not blindly every step, which
                # doubled per-step latency for no gain on DOM-clear pages. The model can
                # still request `look` itself for anything else. The circuit breaker in
                # _do_look turns vision off if the VL endpoint stops answering.
                if self.vision and self._needs_auto_look(obs):
                    await self._do_look(
                        f"For this task: {self.task}\nBriefly (1-3 sentences): the page's "
                        "state; is any text the task needs truncated, and which NUMBER "
                        "expands it ('…more'/'see more'); is anything (modal, popup, cookie "
                        "banner, login) covering the content, and which NUMBER dismisses it; "
                        "which numbered elements matter for the next step.",
                        obs,
                    )

                # Feed this step's fresh visual note into the decision (cleared after the
                # act, so a note whose numbered refs predate a page change is never reused).
                vnote = self.last_vision if (self.last_vision and self.step - self._vision_step <= 1) else ""
                # Reasoning stays full (smart=ON) — it's the brain; cutting it made the
                # agent noticeably worse at picking the right action. The speedup comes
                # from on-demand vision above, not from dumbing the decision down.
                try:
                    # URLs already in the table → ✓rec markers on matching elements, so
                    # the model can SEE which visible items are already recorded.
                    recorded_urls = {llm._norm_url(v) for r in self.data_rows for v in r.values()
                                     if isinstance(v, str) and v.startswith(("http://", "https://"))} or None
                    # Deliberate (WebDreamer-lite) only at consequential/uncertain moments
                    # — stuck page or repeated recent failures — so routine steps stay
                    # single-path (test-time scaling has sharply diminishing returns).
                    recent_err = sum(1 for l in self.logs[-4:] if l.get("kind") == "error")
                    deliberate = self._stuck_steps >= 2 or recent_err >= 2
                    decision = llm.decide(self.task, obs, self.logs, self.thread_memory,
                                          self.smart, vnote, self.vision, self.plan, self.done_items,
                                          recorded_urls, self.notes, self.page_trace, self._stuck_steps,
                                          self.playbooks, self.last_read, deliberate)
                except Exception as e:  # noqa: BLE001
                    self._log("error", f"LLM failed to decide an action: {e}")
                    await asyncio.sleep(1.0)
                    continue

                if decision.get("thought"):
                    self._log("think", str(decision["thought"]))
                self._log("action", _fmt_action(decision, obs))

                action = decision.get("action")

                if action == "done":
                    answer = str(decision.get("answer", "(done)"))
                    # VERIFIER — a strict QA pass before we actually finish. Catches a
                    # premature/wrong 'done' (gave up, collected too few, blank answer,
                    # wandered) and feeds the gap back so the agent keeps working instead
                    # of stopping. Smart-mode only (fast mode trades accuracy for speed),
                    # and capped at 2 rejections so it can never trap the agent in a loop.
                    if self.smart and self._done_rejections < 2:
                        # The summary must cover EVERY artifact type, or the verifier
                        # wrongly rejects a finished task (it once saw "0 rows, nothing
                        # exported" on a screenshot task — while 6 PNGs sat saved — and
                        # sent the agent in circles until the step limit).
                        summary = (f"{len(self.data_rows)} row(s) collected"
                                   + (f", columns={self.data_columns}" if self.data_columns else "")
                                   + (f", exported {self.last_export['filename']}" if self.last_export else ", nothing exported")
                                   + (f", {len(self.shots)} screenshot file(s) SAVED: "
                                      f"{[s.get('filename') for s in self.shots[-8:]]}" if self.shots else ""))
                        try:
                            v = llm.verify_done(self.task, obs, answer, summary, self.logs)
                        except Exception as e:  # noqa: BLE001 — never let QA block finishing
                            v = {"complete": True, "reason": f"verifier error: {e}", "todo": ""}
                        if not v.get("complete", True):
                            self._done_rejections += 1
                            self._log("result", "✗ not done yet — " + (v.get("reason", "") or "")
                                      + ((" → " + v["todo"]) if v.get("todo") else ""))
                            continue  # keep working; do NOT finish
                        if v.get("reason"):
                            self._log("info", f"✓ verifier: {v['reason']}")
                    self._save_pending()  # don't lose data if the model forgot to export
                    self.result = answer
                    self._remember()
                    # LEARN THE SITE (AWM): distill this successful run into a per-domain
                    # playbook so the NEXT run here starts smart instead of re-exploring.
                    # Smart-mode only, best-effort, off-thread; runs with >=3 steps only
                    # (a trivial run teaches nothing).
                    if self.smart and self.step >= 3 and self.last_url:
                        try:
                            pb = await asyncio.to_thread(
                                llm.make_playbook, self.task, store.norm_domain(self.last_url),
                                self.logs, self.result)
                            if pb:
                                store.save_playbook(self.last_url, self.task, pb)
                                self._log("info", f"📖 Playbook situs {store.norm_domain(self.last_url)} disimpan — run berikutnya di situs ini mulai lebih pintar.")
                        except Exception as e:  # noqa: BLE001
                            log.warning("playbook distill failed: %s", e)
                    self.state = "done"
                    self._log("done", self.result)
                    return

                if action == "request_manual":
                    self.ai_enabled.clear()
                    self._log("manual", f"⏸ AI requested manual takeover: {decision.get('reason', '')}")
                    continue  # top of loop handles overlay-clear + wait

                if action == "record_rows":
                    # Hard no-progress guard: two all-dupe batches in a row means the
                    # model is re-reading the same screen — a third record is a wasted
                    # ~25s step. Skip it and demand a scroll/paginate first (one-shot).
                    if self._dupe_records >= 2:
                        self._dupe_records = 0
                        self._log("result", "record_rows SKIPPED: your last 2 batches were all duplicates. "
                                            "SCROLL DOWN or open the NEXT page NOW to reveal new items "
                                            "(items marked ✓rec are already recorded), then record.")
                        continue
                    rows = decision.get("rows")
                    if isinstance(rows, list):
                        new = dup = 0
                        for r in rows:
                            if not isinstance(r, dict):
                                continue
                            r = self._resolve_refs(r, obs)  # {"href_of": N} → real URL
                            # Dedup on the STABLE text columns only — exclude {"shot_of": N}
                            # image cells, whose element index drifts across scrolls and
                            # whose saved filename is unique per capture (would defeat dedup).
                            # Normalize each value (casefold + collapse all whitespace,
                            # incl. NBSP) so trivial variance across scrolls — a double
                            # space, a stray \xa0, different casing — doesn't slip a
                            # duplicate row through. URL-ish values also drop ?query/#frag:
                            # marketplace links carry per-pageload tracking params
                            # (search_id etc.), so a re-record after re-navigation looked
                            # "new" and duplicated rows. Only the SIGNATURE is normalized;
                            # the original row is what gets appended.
                            def _norm_cell(v):
                                s = " ".join(str(v).split()).casefold()
                                if s.startswith(("http://", "https://")):
                                    s = s.split("#", 1)[0].split("?", 1)[0]
                                else:
                                    # Marketplace listings render volatile bracketed tags
                                    # ("[FS] ", "[PROMO] ") inconsistently across loads —
                                    # the same product then re-records under a "new" name.
                                    s = re.sub(r"^(\[[^\]]{1,24}\]\s*)+", "", s)
                                return s
                            sig = tuple(sorted(
                                (str(k), _norm_cell(v)) for k, v in r.items()
                                if not (isinstance(v, dict) and "shot_of" in v)
                            ))
                            sig = hash(sig)  # store the hash, not the full row copy (RAM on long scrapes)
                            if sig in self._row_seen:  # dedupe re-records across scrolls
                                dup += 1
                                continue
                            self._row_seen.add(sig)
                            # Only NOW (row confirmed new) capture screenshots, so we never
                            # screenshot a duplicate. {"shot_of": N} → saved /output/ image.
                            r = await self._resolve_shots(r, obs)
                            self.data_rows.append(r)
                            for k in r.keys():
                                if str(k) not in self.data_columns:
                                    self.data_columns.append(str(k))
                            new += 1
                        msg = f"recorded {new} new row(s) (total {len(self.data_rows)}"
                        msg += f", skipped {dup} dupe(s))" if dup else ")"
                        if new == 0 and dup:
                            # No-progress nudge: re-recording the same visible items was
                            # observed to loop 10+ steps. Tell the model what unblocks it.
                            msg += (" — ALL of these were already recorded. SCROLL DOWN (or open the "
                                    "next page) to reveal NEW items first; do NOT re-record the same ones.")
                            self._dupe_records += 1
                        else:
                            self._dupe_records = 0
                        self._log("result", msg)
                    else:
                        self._log("error", "record_rows needs a 'rows' list")
                    continue

                if action == "export":
                    try:
                        ref = self._export(
                            decision.get("filename") or "export",
                            decision.get("format") or "xlsx",
                            decision.get("columns"),
                        )
                        self._log("file", f"exported {ref['rows']} row(s) → {ref['filename']}")
                    except Exception as e:  # noqa: BLE001
                        self._log("error", f"export failed: {e}")
                    continue

                if action == "write_doc":
                    try:
                        ref = exporter.save_doc(
                            decision.get("title", ""), decision.get("content", ""),
                            decision.get("filename") or "document", decision.get("format") or "docx",
                        )
                        self.last_export = ref  # surface it as the downloadable artifact
                        self._log("file", f"document saved → {ref['filename']}")
                    except Exception as e:  # noqa: BLE001
                        self._log("error", f"write_doc failed: {e}")
                    continue

                if action == "screenshot":
                    if not self._wants_screenshot():
                        # Hard guard: never screenshot unless the task asked for it.
                        # Logged as an error so the model sees it and stops trying.
                        self._log("error", "screenshot rejected: the task did not ask for a screenshot — do not use the screenshot action")
                        continue
                    try:
                        png = await self.browser.capture(
                            decision.get("index"), decision.get("region"), decision.get("full")
                        )
                        ref = exporter.save_image(png, decision.get("filename") or "shot")
                        self.shots.append(ref)
                        self._log("file", f"screenshot saved → {ref['filename']}")
                    except Exception as e:  # noqa: BLE001
                        self._log("error", f"screenshot failed: {e}")
                    continue

                if action == "read_page":
                    txt = await self.browser.read_page()
                    if txt:
                        self.last_read = txt
                        self._log("result", f"read_page: {len(txt)} karakter terbaca — muncul sebagai PAGE CONTENT di langkah berikutnya")
                    else:
                        self._log("error", "read_page gagal membaca halaman")
                    continue

                if action == "note":
                    text = str(decision.get("text", "")).strip()
                    if text:
                        self.notes.append(text[:220])
                        self.notes = self.notes[-8:]
                        self._log("result", f"📝 noted: {text[:100]}")
                    else:
                        self._log("error", "note needs a 'text' (the fact to remember)")
                    continue

                if action == "processed":
                    item = str(decision.get("item", "")).strip()
                    if item:
                        if item not in self.done_items:
                            self.done_items.append(item)
                            self.done_items = self.done_items[-50:]  # bound it
                        self._log("result", f"✓ processed [{len(self.done_items)}]: {item[:90]}")
                    else:
                        self._log("error", "processed needs an 'item' description (what you just finished)")
                    continue

                if action == "look":
                    if not self.vision:
                        self._log("error", "look rejected: vision is off — rely on the DOM text + element list")
                    else:
                        await self._do_look(decision.get("question", ""), obs)
                    continue

                # GROUNDING agent: turn a described intent into the EXACT element number,
                # visually verified — for picking the right look-alike (the correct post's
                # Share, the active Send in a modal, a row in a dense grid) instead of
                # guessing an index. Reuses the vision channel; the answer feeds next decide.
                if action == "locate":
                    if not self.vision:
                        self._log("error", "locate rejected: vision is off — pick from the element list using the [hints], sizes and (#k/N) ordinals")
                    else:
                        intent = (decision.get("intent") or decision.get("question") or "").strip()
                        await self._do_look(
                            "GROUNDING REQUEST. Look at the screenshot (numbered yellow boxes) and find the "
                            f"SINGLE element that best matches this intent:\n\"{intent}\"\n"
                            "Answer with the EXACT NUMBER to use, then one short clause why. If it isn't "
                            "present/visible, say so. If the matching control looks disabled/grayed, say which "
                            "NUMBER must be done first to enable it (e.g. select a recipient). Be precise — this "
                            "number will be clicked.",
                            obs,
                        )
                    continue

                # Sensitive-action guard: pause once for the human. On resume the
                # loop re-decides; if it picks the same flagged action again the ack
                # lets it through (reset below), so we never loop forever on it.
                if self._is_dangerous(decision, obs) and not self._safety_ack:
                    self.ai_enabled.clear()
                    self._safety_ack = True
                    self._log("manual", f"⏸ Sensitive action detected ({_fmt_action(decision, obs)}) — AI paused for your confirmation. Click Resume AI if you really want to proceed.")
                    continue
                self._safety_ack = False

                # No-progress guard: if the previous scroll THIS direction already hit
                # the end (browser.act reported the page didn't move), don't burn another
                # scroll + settle wait re-confirming it — nudge the model to do something
                # else. Hard evidence, so near-zero false positives (a scroll up resets).
                if action == "scroll":
                    dirn = str(decision.get("direction", "down")).lower()
                    if self._scroll_stuck_dir == dirn:
                        # One-shot escape: skip at most twice, then let the scroll run to
                        # re-validate. Without this the guard trapped the model — 6 blocked
                        # attempts in a row, each still burning a full decide (~25s each).
                        self._scroll_skips += 1
                        if self._scroll_skips <= 2:
                            self._log("result", f"skipped scroll {dirn}: already at the end last time (page did not move) — "
                                                "do something else (expand/click an item, click the site's More/Next link "
                                                "to paginate, export, or done).")
                            continue
                        self._scroll_stuck_dir = None
                        self._scroll_skips = 0
                        self._log("result", "letting this scroll run to re-check the page (it may have changed).")

                # No-progress guard for clicks: the model is about to re-click the exact
                # element whose last click changed nothing → that path is a dead loop.
                # Intercept it: don't re-fire; force the eyes (if on) so next step the
                # model can SEE what's wrong, and nudge it to pick a different element.
                if action == "click" and decision.get("index") == self._click_noeffect_idx:
                    self._log("result", f"skipped re-click [{decision.get('index')}]: the last click on it "
                                        "changed nothing — pick a DIFFERENT element, close any overlay, or scroll.")
                    self._click_noeffect_idx = None  # one-shot, so we don't loop on the guard itself
                    if self.vision:
                        await self._do_look(
                            f"For this task: {self.task}\nClicking element "
                            f"[{decision.get('index')}] did nothing. What is actually there — is it "
                            "covered by a popup/modal/overlay (which NUMBER closes it)? Which NUMBER "
                            "is the correct element to click instead?",
                            obs,
                        )
                    continue

                # Remember what page-touching action we're about to take, so the NEXT
                # observe can judge its effect for the page trace ("→ TIDAK berubah").
                if action in ("click", "type", "scroll", "navigate", "go_back", "fill_form",
                              "select_option", "pick_date", "key", "wait", "wait_for"):
                    self._last_touch_action = _fmt_action(decision, obs)[:70]

                try:
                    res = await self.browser.act(decision)
                    self._log("result", res)
                    # The act changed the page → the element indices the vision note
                    # referenced are now stale. Drop it so it can't mislead next step.
                    self.last_vision = ""
                    # Track whether a scroll hit the end, so the next same-direction
                    # scroll is short-circuited above (any other action resets it).
                    if action == "scroll":
                        self._scroll_stuck_dir = (str(decision.get("direction", "down")).lower()
                                                  if "— page did NOT move" in res else None)
                    else:
                        self._scroll_stuck_dir = None
                    # Remember a click that changed nothing, so an immediate re-click of
                    # the SAME index is intercepted above (any other action clears it).
                    if action == "click":
                        noeffect = "did NOT visibly change" in res
                        self._click_noeffect_idx = decision.get("index") if noeffect else None
                        # A dead click is logged as a 'result', not an 'error', so in smart
                        # mode _needs_auto_look won't summon the eyes next step — and the model
                        # may then pick a DIFFERENT wrong element, so the re-click guard never
                        # fires either. Look NOW (while indices are still valid — the page
                        # didn't change) so the next decide sees what's wrong. Fast mode
                        # (smart=False) already looks every step, so gate on self.smart.
                        if noeffect and self.smart and self.vision:
                            await self._do_look(
                                f"For this task: {self.task}\nClicking element "
                                f"[{decision.get('index')}] changed nothing on the page. Is a "
                                "popup/modal/overlay covering it (which NUMBER closes it)? Which "
                                "NUMBER is the correct element to click instead?",
                                obs,
                            )
                    else:
                        self._click_noeffect_idx = None
                except Exception as e:  # noqa: BLE001
                    self._log("error", f"Action failed: {e}")
            # (no auto-stop branch: the while-loop only exits via user Stop or `done` —
            # a run never terminates on its own; the step window pauses instead.)

            if self._stop:
                self._save_pending()  # stopping mid-run still saves what was gathered
                if not self.result:
                    self.result = (f"⏹ Stopped — collected {len(self.data_rows)} row(s)."
                                   if self.data_rows else "⏹ Stopped before finishing.")
                self._remember()  # keep the (partial) task in the chat history
                self.state = "idle"
                self._log("info", "Stopped by user.")
            elif self.state not in ("done", "error"):
                self.state = "done"
        except Exception as e:  # noqa: BLE001
            self.state = "error"
            self._log("error", f"Loop error: {e}")

    # ---- controls (called from API; flags only, no page access) --------------
    def pause(self) -> None:
        if self.ai_enabled:
            self.ai_enabled.clear()
        if self.state == "running":
            self.state = "paused"
        self._log("manual", "✋ Manual mode active — AI paused. Do what you need in the browser window, then click Resume AI.")

    def resume(self) -> None:
        if self.ai_enabled:
            self.ai_enabled.set()

    async def stop(self) -> None:
        self._stop = True
        if self.ai_enabled:
            self.ai_enabled.set()  # unblock a paused loop so it can see _stop
        self._log("info", "Stop requested…")

    # ---- manual takeover in the dashboard preview ----------------------------
    async def manual_input(self, msg: dict) -> None:
        """Forward one dashboard input event to the page — only when the AI isn't
        running. The state is re-checked INSIDE the lock to close the TOCTOU with
        the agent loop (which acquires the same lock to act)."""
        if not self.browser.started or self.state == "running":
            return
        async with self.browser._lock:
            if self.state == "running":
                return
            try:
                await self.browser.apply_input(msg)
            except Exception:  # noqa: BLE001 — detached page / bad event; drop it
                pass

    async def manual_goto(self, url: str) -> None:
        if not self.browser.started:
            raise RuntimeError("no browser — start a task first")
        async with self.browser._lock:
            if self.state == "running":
                raise RuntimeError("AI is running — take over first")
            await self.browser._goto(url)

    def status(self) -> dict:
        return {
            "state": self.state,
            "task": self.task,
            "step": self.step,
            "max_steps": config.MAX_STEPS,
            "unlimited": self.unlimited,
            "vision": self.vision,
            "ai_enabled": bool(self.ai_enabled and self.ai_enabled.is_set()),
            # Live page URL (reflects manual navigation); falls back to the loop's last.
            "url": self.browser.current_url() or self.last_url,
            "title": self.last_title,
            "result": self.result,
            "data_rows": len(self.data_rows),
            "export": self.last_export,
            "shots": self.shots,
            "thread_id": self.thread_id,
            "thread_count": self.thread_count,
            "logs": self.logs[-100:],
        }
