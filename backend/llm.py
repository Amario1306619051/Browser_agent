"""vLLM client (OpenAI-compatible endpoint). This is the *brain* of the browser
agent: given the current page state it decides the single next action as a JSON
object.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter

from openai import OpenAI

import config

log = logging.getLogger(__name__)

_client_singleton: OpenAI | None = None


def _client() -> OpenAI:
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = OpenAI(
            api_key=config.VLLM_API_KEY,
            base_url=config.VLLM_BASE_URL,
            timeout=90,
        )
    return _client_singleton


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# Qwen3 is a reasoning model: with thinking ON it spends minutes emitting a
# <think> block and can 504 the gateway. We disable it and instead ask the model
# to put a one-line "thought" inside the JSON.
_NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
_MAX_ATTEMPTS = 3

_SYSTEM = (
    "You are an autonomous web-browsing agent driving a REAL Chromium browser.\n"
    "Each turn you get the current page (URL, title, visible text) and a NUMBERED "
    "list of interactive elements. Reply with EXACTLY ONE JSON object for the next "
    "single action. No prose, no markdown fences — JSON only.\n\n"
    "Shape: {\"thought\": \"<one short sentence, in the user's language>\", "
    "\"action\": \"<name>\", ...args}\n\n"
    "Actions:\n"
    "- {\"action\":\"navigate\",\"url\":\"https://...\"}            open a URL\n"
    "- {\"action\":\"click\",\"index\":N}                           click element N\n"
    "- {\"action\":\"type\",\"index\":N,\"text\":\"...\",\"submit\":true}  type into field N (submit = press Enter)\n"
    "- {\"action\":\"fill_form\",\"fields\":[{\"index\":N,\"text\":\"...\"},...],\"submit\":true,\"submit_index\":M}  fill MANY text fields in ONE step (fast — no re-think per field); submit_index = button to click, or submit:true presses Enter on the last field\n"
    "- {\"action\":\"select_option\",\"index\":N,\"value\":\"...\"}       pick an option in a <select> dropdown by its visible label/value (type does NOT work on <select>)\n"
    "- {\"action\":\"pick_date\",\"index\":N,\"date\":\"YYYY-MM-DD\"}      set a date-input field (e.g. a ticket departure date)\n"
    "- {\"action\":\"wait_for\",\"text\":\"...\"}                        wait until some TEXT appears on the page (use instead of a fixed wait when results/content are loading)\n"
    "- {\"action\":\"scroll\",\"direction\":\"down|up\",\"screens\":3,\"amount\":1200,\"wait\":1}  scroll. "
    "Scroll is for LOADING more content — NOT for reading (use read_page). THREE modes: "
    "(a) LOOKING FOR something specific → add \"until\":\"<text>\" — scrolls screen-by-screen and "
    "AUTO-STOPS the moment that text is visible (never overshoots; says how far it got); "
    "(b) SKIM/bulk coverage of a feed → \"screens\": 2-4; "
    "(c) careful positioning near one item → small \"amount\" ~300-600px. "
    "Results include your page position (~%). Prefer `until` whenever you know what you're looking "
    "for — and make the until-text DISTINCTIVE (a product name, an author, an exact phrase), not a "
    "generic word that also appears in menus/table-of-contents (it stops at the FIRST sighting)\n"
    "- {\"action\":\"go_back\"}                                      browser back\n"
    "- {\"action\":\"wait\",\"seconds\":2}                            wait for the page to settle\n"
    "- {\"action\":\"request_manual\",\"reason\":\"...\"}             hand control to the human\n"
    "- {\"action\":\"record_rows\",\"rows\":[{\"col\":\"val\",...}]}    collect data rows for a table/CSV/Excel\n"
    "- {\"action\":\"export\",\"format\":\"xlsx|csv\",\"filename\":\"...\",\"columns\":[...]}  write the collected rows to a file\n"
    "- {\"action\":\"write_doc\",\"title\":\"...\",\"content\":\"...\",\"filename\":\"...\"}  write a Word .docx document you compose (for a report/summary/letter the task asks for; content may use #/##/### headings and - bullets)\n"
    "- {\"action\":\"screenshot\",\"index\":N,\"filename\":\"...\"}    save a PNG of element N (omit index = current view; add \"full\":true for the whole page)\n"
    "- {\"action\":\"look\",\"question\":\"...\"}                      SEE the page — a vision model looks at a screenshot (with the numbered boxes) and answers your question\n"
    "- {\"action\":\"locate\",\"intent\":\"...\"}                      GROUND a target — the vision model returns the EXACT element NUMBER matching your description (e.g. 'the Send button inside the open share modal'); use before any click you're unsure of\n"
    "- {\"action\":\"read_page\"}                                    READ the whole current page's text in ONE step (it appears as PAGE CONTENT next step) — use this to read an article/post/details; NEVER scroll just to read\n"
    "- {\"action\":\"note\",\"text\":\"...\"}                          jot a FACT you'll need in later steps (a post's key content, what an image shows, a page's structure) — notes persist across steps in YOUR NOTES\n"
    "- {\"action\":\"processed\",\"item\":\"...\"}                     mark ONE item finished (e.g. 'shared Ophthalytics post') so you NEVER repeat it — this is NOT done (which ends the whole task)\n"
    "- {\"action\":\"done\",\"success\":true,\"answer\":\"<result for the user>\"}  task finished\n\n"
    "Rules:\n"
    "- If the task asks to compile/collect data into a table, list, CSV, or Excel: as you "
    "read each item (scroll / paginate as needed), call record_rows with one object per "
    "item, using EXACTLY the column names the user asked for as keys. Call record_rows "
    "across as many steps as you need, then call export once at the end (format 'xlsx' for "
    "Excel, 'csv' otherwise). Don't dump everything in one giant action — record in batches.\n"
    "- Be THOROUGH on 'collect / find all' tasks: keep scrolling and recording NEW items "
    "until you've gone through a good amount of the results (scroll several screens) or you "
    "stop finding new relevant ones. Do NOT export and call done after just a handful. If the "
    "user gave a target number, collect at least that many before finishing.\n"
    "- EXPAND truncated content BEFORE you read, analyze, or record it. Posts, comments, "
    "descriptions, bios and reviews are often cut off behind a control like '…more', 'see "
    "more', 'read more', 'show more', '…see more', 'lihat selengkapnya', or a trailing '…'. "
    "If the text you need ends with '…' or such a control exists, CLICK it first to reveal the "
    "full text, then re-read the page and continue. Never analyze or answer from half-truncated "
    "text — expand it first.\n"
    "- Elements marked •new just APPEARED since the previous step (a modal/dropdown opened, new "
    "feed items loaded) — they're usually the direct result of your last action; look there first.\n"
    "- An element may show a [hint] of what a CLICK will DO — use it to predict the effect "
    "BEFORE clicking (and don't re-click something already in the state you want): menu = opens "
    "a dropdown/menu/popup; menu-open = already expanded (just read it, don't click again); "
    "tgl:on / tgl:off = a toggle's CURRENT state; submit = submits a form; expand = reveals "
    "hidden/truncated text; tab = opens a NEW browser tab.\n"
    "- Fill EVERY requested column with the item's real visible value — never leave one blank.\n"
    "- For a link/URL column, set the value to {\"href_of\": N} where N is the element index "
    "whose link you want — the system fills in its EXACT full URL (no copy errors). Pick the "
    "link to the ITEM ITSELF: a post's own permalink (usually its TIMESTAMP link like '18h' / "
    "'2w' / 'edited'), a product's page, a job's page — NOT the author's name, their profile "
    "(/in/...), or a company page (/company/...). If truly no such element exists, copy the "
    "full href shown after '->'.\n"
    "- For an IMAGE/photo column where the user wants the PICTURE ITSELF captured (a "
    "screenshot — e.g. 'kolom gambar di-screenshot', a product photo, a thumbnail), set the "
    "cell value to {\"shot_of\": N} where N is the element index of that image/product card. "
    "PICK THE BIG element — the product CARD or IMAGE (look at the WxH size shown for each "
    "element and choose a large one, e.g. ~120x120 or bigger), NEVER a tiny icon/button like "
    "a 17x17 wishlist/cart/star. Use the SAME N as the product's href_of when they are the "
    "same card link. The system screenshots element N (auto-expanding to the product card if "
    "you pick something too small), saves it, and embeds the image in the Excel file. Use this "
    "ONLY when the user wants the actual picture; for an image URL use {\"href_of\": N}.\n"
    "- Only record items you haven't recorded yet — after scrolling, record the NEW items. "
    "Elements marked ✓rec are ALREADY in your table: skip them; record only unmarked items. "
    "If everything relevant on screen is ✓rec, scroll or go to the next page first.\n"
    "- Record AT MOST 5 items per record_rows call (fewer is fine). Recording too many "
    "at once makes the JSON response too long and it gets cut off — use several smaller "
    "record_rows calls across steps instead.\n"
    "- Use ONLY element indices that appear in the current list. The list is rebuilt "
    "every turn — never reuse an old index.\n"
    "- One clear step at a time. After typing a search query, set submit:true.\n"
    "- Filling a FORM (login, sign-up, checkout, a search with several fields)? Use ONE "
    "fill_form with ALL the text fields at once — do NOT type them one per step (that's slow). "
    "For a <select> dropdown use select_option; for a date field use pick_date (both separate "
    "from fill_form). After submitting, use wait_for the results text instead of a blind wait.\n"
    "- If you see a CAPTCHA, Cloudflare 'verify you are human', a bot-check, or a "
    "login wall you cannot pass, DO NOT try to solve it — return request_manual with "
    "a short reason. A human will solve it and resume you.\n"
    "- If navigating to a site fails (error page, blank, or it won't load) DON'T just "
    "retry the same URL. Try another route: search for it on https://www.google.com "
    "(or use the site's own search), click the result, or go to a different but valid "
    "URL for the same site. If it still won't work after a couple of tries, request_manual.\n"
    "- If a page LACKS the control you need (e.g. a marketplace homepage with NO search box — "
    "some sites serve a login/promo page), do NOT burn steps hunting for it: navigate DIRECTLY "
    "to the site's search-results URL (most use /search?q=... or ?search[keywords]=...), or "
    "search the product on https://www.google.com with the site name and click the result.\n"
    "- If you ended up on the WRONG page (you clicked a link that took you off-task — an "
    "external site, a profile, an ad), RECOVER IT YOURSELF: use go_back, or navigate "
    "straight to the URL the task needs (you usually know it). Do NOT request_manual just "
    "because you wandered off — only hand off for things you truly cannot do (CAPTCHA / "
    "login wall / payment). Getting lost is YOUR job to fix.\n"
    "- Do NOT call done unless the task is genuinely COMPLETE. If you're confused, stuck, "
    "or unsure what to do next, do NOT give up with done or request_manual — instead "
    "re-read the page, use `look` to SEE it, go_back, or navigate to where you need to be.\n"
    "- NEVER perform payments, purchases, deletions, or other irreversible / sensitive "
    "submits on your own — return request_manual so the human can confirm.\n"
    "- ONLY use the screenshot action when the task EXPLICITLY asks to screenshot / "
    "capture / 'tangkap layar' something. For any other task, never take a screenshot.\n"
    "- WRITING something about an item (a comment on a post, a reply, a summary)? First READ "
    "it fully (expand '…more'; use look if it's an image) and `note` its key content. Then "
    "write text that references THOSE specifics (the author's point, a detail from the image) "
    "— NEVER post a generic comment that could fit any post. Your notes survive across steps; "
    "element numbers inside them don't.\n"
    "- Doing the SAME thing to MANY items (share each post, apply to each job, message each "
    "person)? The instant you FINISH one, call 'processed' with a short unique description "
    "(author + topic), THEN move on. BEFORE you act on an item, check the ALREADY COMPLETED "
    "list above — if it's already there, SKIP it and scroll to the NEXT new one. This is how "
    "you avoid sending/sharing the SAME post again.\n"
    "- Before acting, check RECENT ACTIONS: if the task is already accomplished "
    "(e.g. the screenshot was saved, the file was exported, the answer was found), "
    "call done immediately — NEVER repeat an action that already succeeded.\n"
    "- If a scroll result says the page did NOT move, you've hit the bottom (nothing more "
    "to load) — stop scrolling: export/finish or try something else, don't keep scrolling.\n"
    "- You are TEXT-based: you only get the DOM text + element list, not the picture. When "
    "that isn't enough — the visible text/labels are ambiguous, several elements look the "
    "same, the layout matters, you can't tell WHICH element to click, the element list is "
    "empty/odd, or something seems to be covering the page — use the 'look' action to have a "
    "vision model actually SEE the screen and answer a specific question (e.g. 'which number "
    "is the Apply button for the backend role?' or 'is a popup covering the jobs, and which "
    "number closes it?'). A VISUAL OBSERVATION block will then appear; use it to act. Don't "
    "overuse look — only when the text genuinely isn't enough.\n"
    "- Look-alike buttons (several with the SAME label) each show @\"...\" — the opening text "
    "of the post/product/card they belong to. To click THE RIGHT ONE (e.g. the Share/Send of a "
    "specific post), MATCH the @context to your target's author/text and use that index. NEVER "
    "click a Share/Send/Like whose @context does not match the item you are working on.\n"
    "- GROUND before you guess: when you must pick a SPECIFIC element among look-alikes — the "
    "right post's Share/Repost button (not another post's), the active Send inside an open "
    "share/send modal, the correct row in a dense list, or ANY important/irreversible click — "
    "do NOT guess the index. Call 'locate' with a precise intent ('the Send button inside the "
    "open Send-modal that sends to Fidela') and the vision model returns the exact NUMBER (and "
    "if the target is disabled/grayed, which NUMBER to do first to enable it). Then act on that "
    "number. If a click reported 'page did NOT visibly change', locate before re-clicking — "
    "don't keep clicking the same/another wrong element.\n"
    "- Before any CONSEQUENTIAL click (Send/Submit/Share/anything hard to undo), briefly "
    "simulate in your head what will happen after the click and whether the target is the "
    "right one — commit only if the predicted outcome matches the task.\n"
    "- When the goal is achieved, return done with a clear answer for the user."
)


def _strip(s: str) -> str:
    s = _THINK_RE.sub("", s).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_json(s: str) -> dict:
    """Pull the first balanced {...} object out of the model output. Brace
    counting is string-aware so braces inside JSON string values (e.g. a thought
    like 'click the {save} button') don't end the object early."""
    s = _strip(s)
    start = s.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in: {s[:200]!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start : i + 1])
    raise ValueError(f"unbalanced JSON in: {s[:200]!r}")


def _short_href(href: str) -> str:
    # Drop query string / fragment (mostly tracking params) so the model sees the
    # full, clean URL path instead of a path truncated mid-slug.
    href = href.split("#", 1)[0].split("?", 1)[0]
    return href[:200]


def _is_noise_href(href: str, page_url: str) -> bool:
    """A href that carries NO navigational information — showing it only gives the
    text brain a meaningless string to (wrongly) latch onto. Drops in-page anchors,
    javascript:/mailto:/tel: pseudo-links, and links that just point back at the
    current page. (Real targets keep their href for the {"href_of": N} mechanism.)"""
    h = href.strip()
    low = h.lower()
    if h in ("", "#") or low.startswith(("javascript:", "mailto:", "tel:", "#")):
        return True
    if page_url and h.split("#", 1)[0] == page_url.split("#", 1)[0]:
        return True
    return False


def _norm_url(u: str) -> str:
    """Same normalization the dedup signature uses for URLs (strip ?query/#frag,
    casefold) so the ✓rec marker and dedup agree on what 'already recorded' means."""
    return (u or "").split("#", 1)[0].split("?", 1)[0].strip().casefold()


def _elements_block(elements: list[dict], page_url: str = "", recorded_urls: set | None = None) -> str:
    # Count repeated labels so identical controls ("Apply" ×10, "Beli" on every card)
    # get a (#k/N) ordinal in DOM order — a textual tiebreaker so the model can pick
    # the RIGHT one (and the order lines up with the numbered vision boxes).
    dup = Counter(lbl for e in elements if (lbl := (e.get("label") or "").strip()))
    nth: dict = {}
    lines = []
    for e in elements:
        # Show the TRUE control type for semantics-free wrappers — a <div role=tab>
        # reads as <tab>, not a meaningless <div>; real tags keep their own name.
        tag = e["role"] if (e.get("role") and e.get("tag") in ("div", "span", "li", "p", "summary")) else e.get("tag", "")
        if e.get("type"):
            tag += " " + e["type"]
        label = (e.get("label") or "").strip()
        line = f'[{e.get("index")}] <{tag}> "{label}"'
        if label and dup[label] > 1:
            nth[label] = nth.get(label, 0) + 1
            line += f" (#{nth[label]}/{dup[label]})"
            # Owning-card context — ONLY for look-alike labels, so a "Share" among ten
            # reads as Share @"<post author/opening text>" and the model can match the
            # button to ITS post textually instead of guessing which twin to click.
            ctx = (e.get("ctx") or "").strip()
            if ctx and ctx.casefold() != label.casefold():
                line += f' @"{ctx[:48]}"'
        # Size hint — lets the model pick the big product card/image for shot_of and
        # avoid tiny icons; only when known.
        w, h = e.get("w"), e.get("h")
        if isinstance(w, int) and isinstance(h, int):
            line += f" {w}x{h}"
        href = (e.get("href") or "").strip()
        if href and not _is_noise_href(href, page_url):
            line += f" -> {_short_href(href)}"
        # Behavior hint (omit-when-empty) — what a click DOES, so the model predicts
        # the effect before clicking. Vocabulary taught in the system prompt.
        act = (e.get("act") or "").strip()
        if act:
            line += f" [{act}]"
        # Already-recorded marker: this link's URL is in the collected table. Makes
        # "which items are NEW" visible — without it the model re-recorded the same
        # visible batch for 10+ steps (it had no way to tell new from done).
        if recorded_urls and href and _norm_url(href) in recorded_urls:
            line += " ✓rec"
        # Change-observation marker (Agent-E style): this element was NOT in the
        # previous observation of the same page — i.e. it just appeared (a modal
        # opened, lazy content mounted). Tells the model what its last action did.
        if e.get("is_new"):
            line += " •new"
        lines.append(line)
    return "\n".join(lines) or "(no interactive elements found)"


def _history_block(logs: list[dict]) -> str:
    # Include errors so the model can self-correct (e.g. after an out-of-range
    # index or a type into a non-fillable element).
    # "file" is included so the model SEES that an export/screenshot/document action
    # SUCCEEDED — leaving it out made file successes invisible in RECENT ACTIONS, and
    # the model re-fired the same write_doc/screenshot in a loop (16 copies once).
    relevant = [l for l in logs if l.get("kind") in ("action", "result", "file", "manual", "error")]
    recent = relevant[-12:]
    # Errors are the ONLY history lines that drive self-correction, so never let a
    # recent one fall off the 12-line window on a chatty stretch: pull any error from
    # a wider window back in, merged in chronological order (deduped by identity).
    wide_errors = [l for l in relevant[-40:] if l.get("kind") == "error"]
    if wide_errors:
        in_recent = {id(l) for l in recent}
        extra = [l for l in wide_errors if id(l) not in in_recent]
        if extra:
            pos = {id(l): i for i, l in enumerate(relevant)}
            recent = sorted(recent + extra, key=lambda l: pos.get(id(l), 0))
    if not recent:
        return "(none yet)"
    return "\n".join(f"- {l['text']}" for l in recent)


# URL schemes that aren't real web navigation (mirrors browser._BAD_SCHEME_RE) — so a
# bad navigate URL is caught pre-flight (in-call retry) not at goto() (a lost step).
_BAD_URL_SCHEME = re.compile(
    r"^\s*(javascript|data|file|blob|vbscript|about|chrome|chrome-extension|ftp):", re.IGNORECASE)
# <input type=...> values that are NOT fillable text fields.
_NON_TEXT_INPUT = {"checkbox", "radio", "button", "submit", "reset", "file", "range", "color", "image"}


def _validate(decision: dict, obs: dict) -> None:
    """Reject malformed decisions so the call self-corrects via the in-call retry,
    instead of failing at the Playwright layer (bad index -> timeout; type into a
    button -> a wasted click+throw; prose URL -> ~30s DNS hang). Each lost step costs
    ~5-10s, so catching it here — same call — is a real accuracy win. The word 'index'
    in an error triggers the valid-index dump in the retry."""
    action = decision.get("action")
    by_idx = {e.get("index"): e for e in obs.get("elements", [])}
    if action in ("click", "type"):
        idx = decision.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx not in by_idx:
            raise ValueError(f"action '{action}' has invalid/out-of-range index {idx!r}")
        if action == "type":
            # Guard-first: reject ONLY elements that are provably not text inputs, so a
            # <div contenteditable> / <input role=combobox> search box (which the DOM
            # snapshot can't always flag) still passes. NEVER reject on the [act] token
            # — menu/menu-open legitimately appear on real combobox search inputs.
            el = by_idx.get(idx, {})
            tag = (el.get("tag") or "").lower()
            etype = (el.get("type") or "").lower()
            if tag in ("a", "button", "select", "summary") or (tag == "input" and etype in _NON_TEXT_INPUT):
                raise ValueError(f"index {idx} (<{tag}>) is not a text field — use 'click', not 'type'")
    elif action == "navigate":
        url = str(decision.get("url", "")).strip()
        if not url:
            raise ValueError("action 'navigate' is missing 'url'")
        if _BAD_URL_SCHEME.match(url):
            raise ValueError(f"navigate url scheme not allowed ({url[:40]!r}) — give a real http(s) URL")
        if " " in url and "://" not in url:
            raise ValueError(f"navigate url looks like prose, not a URL ({url[:60]!r}) — give a real URL or use the site's search box")
    elif action == "record_rows":
        rows = decision.get("rows")
        if not isinstance(rows, list):
            raise ValueError("action 'record_rows' requires a 'rows' array")
        valid = set(by_idx)
        for r in rows:
            if not isinstance(r, dict) or not r:
                raise ValueError("record_rows has an empty row — fill the requested columns with the item's real values")
            usable = False  # a row needs ≥1 real text value or a valid ref cell
            for v in r.values():
                if isinstance(v, dict) and ("href_of" in v or "shot_of" in v):
                    refk = "href_of" if "href_of" in v else "shot_of"
                    ri = v.get(refk)
                    if isinstance(ri, bool) or not isinstance(ri, int) or ri not in valid:
                        raise ValueError(f"record_rows {refk} index {ri!r} is not a current element index — re-pick from the list shown now")
                    usable = True
                elif str(v).strip():
                    usable = True
            if not usable:
                raise ValueError("record_rows row has no usable values — give each column the item's real text or a valid {\"href_of\"/\"shot_of\": N}")
    elif action == "fill_form":
        fields = decision.get("fields")
        if not isinstance(fields, list) or not fields:
            raise ValueError("action 'fill_form' needs a non-empty 'fields' array of {index, text}")
        for f in fields:
            fi = f.get("index") if isinstance(f, dict) else None
            if isinstance(fi, bool) or not isinstance(fi, int) or fi not in by_idx:
                raise ValueError(f"fill_form field index {fi!r} is not a current element index")
    elif action in ("select_option", "pick_date"):
        idx = decision.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx not in by_idx:
            raise ValueError(f"action '{action}' has invalid/out-of-range index {idx!r}")


def _memory_block(memory: list[dict] | None) -> str:
    if not memory:
        return ""
    lines = []
    for i, t in enumerate(memory, 1):
        result = (t.get("result") or "").strip().replace("\n", " ")[:600]
        lines.append(f"{i}. Task: {(t.get('task') or '').strip()[:300]}\n   Result: {result}")
    return (
        "CONVERSATION MEMORY — earlier tasks you completed in this thread (oldest first). "
        "Use it for context and to resolve references like 'it' / 'that one':\n"
        + "\n".join(lines)
        + "\n\n"
    )


_PLAYBOOK_SYSTEM = (
    "You are distilling a web-automation agent's SUCCESSFUL run into a short reusable "
    "PLAYBOOK for that website, so future runs on the same site start smart instead of "
    "re-learning it. Write 4-8 terse lines covering: the working route (URLs/menus), the "
    "order of steps that worked, site quirks hit and how they were beaten (popups, lazy "
    "load, disabled buttons, where the real Share/Send lives), and what to avoid. Refer to "
    "controls by their LABEL/appearance — NEVER by element index/number (indices change "
    "every page load). No preamble; just the lines."
)


def make_playbook(task: str, domain: str, logs: list[dict], result: str) -> str:
    """One-shot distillation of a finished successful run into a per-site recipe
    (the AWM idea: workflows induced from experience). Best-effort; '' on failure."""
    recent = [l for l in logs if l.get("kind") in ("action", "result", "error", "vision")][-60:]
    trace = "\n".join(f"- {l['kind']}: {l['text'][:150]}" for l in recent)
    user = (f"SITE: {domain}\nTASK that succeeded: {task}\n\nRUN RESULT: {result[:400]}\n\n"
            f"RUN TRACE:\n{trace}\n\nWrite the playbook lines now.")
    try:
        resp = _client().chat.completions.create(
            model=config.VLLM_MODEL,
            messages=[{"role": "system", "content": _PLAYBOOK_SYSTEM},
                      {"role": "user", "content": user}],
            temperature=0.2,
            max_tokens=600,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return _strip(resp.choices[0].message.content or "").strip()[:1800]
    except Exception as e:  # noqa: BLE001
        log.warning("make_playbook failed: %s", e)
        return ""


_PLAN_SYSTEM = (
    "You are a planning assistant for a web-automation agent that drives a real browser. "
    "Given the user's task, write a SHORT concrete plan — the ordered sub-steps to do it "
    "(navigate, search, expand, scroll, collect, export, etc.). Rules: 3-7 steps max, ONE "
    "line each, imperative, numbered. If the task is trivial, 1-2 steps is fine. No preamble, "
    "no prose — just the numbered steps. Keep them general enough to adapt as the page reveals "
    "itself (the agent re-plans nothing; it just follows this as a checklist)."
)


def make_plan(task: str, start_url: str = "", playbooks: list[dict] | None = None) -> str:
    """One-shot strategic plan made at the START of a run (the Planner agent). Returns a
    short numbered checklist the decide() brain carries as context every step — so it
    keeps the big picture and doesn't wander / stop early. Empty string on failure (the
    agent just runs without a plan). thinking OFF: a plan is a cheap, reliable list.
    Playbooks from previous successful runs on the same site shape the plan (AWM-style)."""
    pb = ""
    if playbooks:
        pb = ("\nWhat WORKED on this site in previous runs (shape the plan around it):\n"
              + "\n".join(str(p.get("playbook", ""))[:600] for p in playbooks[:2]) + "\n")
    user = (f"TASK: {task}\n" + (f"Starting URL: {start_url}\n" if start_url else "")
            + pb + "\nWrite the numbered plan.")
    try:
        resp = _client().chat.completions.create(
            model=config.VLLM_MODEL,
            messages=[{"role": "system", "content": _PLAN_SYSTEM},
                      {"role": "user", "content": user}],
            temperature=0.2,
            max_tokens=500,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return _strip(resp.choices[0].message.content or "").strip()[:1200]
    except Exception as e:  # noqa: BLE001
        log.warning("make_plan failed: %s", e)
        return ""


def decide(task: str, obs: dict, logs: list[dict], memory: list[dict] | None = None,
           think: bool = True, vision: str = "", vision_available: bool = True,
           plan: str = "", done_items: list[str] | None = None,
           recorded_urls: set | None = None, notes: list[str] | None = None,
           page_trace: list[str] | None = None, stuck: int = 0,
           playbooks: list[dict] | None = None, read_content: str = "",
           deliberate: bool = False) -> dict:
    """Ask the model for the next action. Returns the parsed JSON dict.
    Raises on repeated failure so the agent loop can log + skip the step.

    `vision` is an optional textual observation from the VL model (from a `look`
    action / auto-escalation) — the agent's "eyes" describing what's on screen.
    `vision_available` False = the look action is disabled (no VL endpoint / toggle
    off); we tell the model so it doesn't keep emitting look and burning steps."""
    vision_block = ""
    if vision and vision.strip():
        if think:
            head = ("VISUAL OBSERVATION (a vision model just looked at the CURRENT screen — "
                    "trust it for layout / which numbered element to use / what's covering the "
                    "page; ignore it if you've since navigated):\n")
        else:
            # Fast mode (no step-by-step reasoning): the eyes ARE the substitute brain,
            # so make them binding on element SELECTION — the model can't arbitrate a
            # DOM-label-vs-vision conflict without reasoning. Scope strictly to which
            # number / what's covering the page; task-completion stays the model's call.
            head = ("VISUAL OBSERVATION (a vision model just looked at the CURRENT screen). You "
                    "are in FAST mode, so this is AUTHORITATIVE on WHICH numbered element to act "
                    "on and what is covering the page: if it names a number, use THAT number; if "
                    "it conflicts with a DOM label, FOLLOW THE OBSERVATION. (It does not decide "
                    "whether the task is done — that stays your call.):\n")
        vision_block = head + f"{vision.strip()}\n\n"
    elif not vision_available:
        vision_block = (
            "NOTE: the 'look' action is DISABLED right now — do not use it; rely on the "
            "page text + element list below.\n\n"
        )
    plan_block = (f"YOUR PLAN (made at the start — follow it, tick steps off, adapt if the page "
                  f"differs; don't call done until the plan is actually achieved):\n{plan.strip()}\n\n"
                  if plan and plan.strip() else "")
    playbook_block = ""
    if playbooks:
        lines = []
        for p in playbooks[:2]:
            lines.append(f"(dari task: {str(p.get('task',''))[:80]})\n{str(p.get('playbook',''))[:900]}")
        playbook_block = (
            "SITE PLAYBOOK — how this site was successfully worked in PREVIOUS runs. "
            "Follow it as guidance (the site may have changed; verify as you go, and "
            "NEVER trust element numbers from it — only labels/routes/strategies):\n"
            + "\n---\n".join(lines) + "\n\n"
        )
    read_block = ""
    if read_content and read_content.strip():
        read_block = (
            "PAGE CONTENT (full text you read with read_page — answer/analyze from THIS, "
            "no need to scroll to read):\n" + read_content.strip()[:8000] + "\n\n"
        )
    trace_block = ""
    if page_trace:
        trace_block = (
            "PAGE HISTORY — what your recent actions actually DID to the page (your memory "
            "of the last frames; use it to notice when you're going in circles):\n"
            + "\n".join(f"- {t}" for t in page_trace[-5:]) + "\n\n"
        )
    if stuck >= 3:
        trace_block += (
            f"⚠ STUCK: the page has NOT changed for your last {stuck} actions. Your current "
            "approach is FAILING — do NOT repeat anything similar. Change strategy NOW: a "
            "DIFFERENT element, close a blocking overlay, go_back, navigate directly to the "
            "URL you need, or `locate` to visually pin the right target.\n\n"
        )
    notes_block = ""
    if notes:
        notes_block = (
            "YOUR NOTES (facts you observed earlier — post contents, image descriptions, "
            "structures. Element NUMBERS mentioned in them are STALE; use these for content "
            "and context only):\n" + "\n".join(f"- {n}" for n in notes[-8:]) + "\n\n"
        )
    done_block = ""
    if done_items:
        done_block = (
            "ALREADY COMPLETED — you ALREADY did each of these, do NOT repeat them; move on to "
            "the NEXT item you haven't done yet:\n"
            + "\n".join(f"- {d}" for d in done_items[-30:]) + "\n\n"
        )
    user = (
        _memory_block(memory)
        + f"TASK: {task}\n\n"
        + plan_block
        + playbook_block
        + read_block
        + trace_block
        + notes_block
        + done_block
        + f"CURRENT PAGE\nURL: {obs.get('url','')}\nTitle: {obs.get('title','')}\n"
        f"scroll {obs.get('scrollY',0)} / {obs.get('scrollH',0)} px\n\n"
        f"VISIBLE PAGE TEXT (truncated):\n{(obs.get('text') or '')[:2500]}\n\n"
        f"INTERACTIVE ELEMENTS (index: tag \"label\"):\n{_elements_block(obs.get('elements', []), obs.get('url', ''), recorded_urls)}\n\n"
        + vision_block
        + f"RECENT ACTIONS:\n{_history_block(logs)}\n\n"
        + (
            # WebDreamer-lite (arXiv:2411.06559): at consequential/uncertain moments,
            # simulate candidate outcomes INSIDE the same thinking pass before choosing.
            # The verified ablation says the simulation step (not candidate sampling) is
            # what drives the gain — and folding it into one call keeps cost flat.
            "DELIBERATE (this step is consequential or you have been failing): in your "
            "reasoning, list 2-3 candidate next actions, PREDICT each one's outcome on "
            "this page in one line (what will change, what could go wrong), then pick "
            "the best. Still reply with exactly ONE JSON action object.\n\n"
            if deliberate else ""
        )
        + "Reply with ONE JSON action object now."
    )

    # The valid index set, for the corrective message when a bad index is the fault.
    valid_idx = sorted(e.get("index") for e in obs.get("elements", [])
                       if isinstance(e.get("index"), int) and not isinstance(e.get("index"), bool))
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user},
    ]
    last: Exception | None = None
    for attempt in range(_MAX_ATTEMPTS):
        raw = ""
        try:
            resp = _client().chat.completions.create(
                model=config.VLLM_MODEL,
                messages=messages,
                temperature=0.2,
                # Generous so a record_rows batch (rows of long names + URLs) is
                # never cut off mid-JSON, which would fail to parse.
                max_tokens=3000,
                # Thinking ON lets the model actually reason (understand the task,
                # adapt scroll, pick the right element) — slower but much smarter.
                extra_body={"chat_template_kwargs": {"enable_thinking": think}},
            )
            raw = resp.choices[0].message.content or ""
            decision = _extract_json(raw)
            if not decision.get("action"):
                raise ValueError(f"missing 'action' in {decision!r}")
            _validate(decision, obs)
            return decision
        except Exception as e:  # noqa: BLE001 — cold start 504 / bad JSON: retry
            last = e
            log.warning("decide() failed (attempt %d/%d): %s", attempt + 1, _MAX_ATTEMPTS, e)
            # If the model actually REPLIED but the reply was bad (bad index, missing
            # action, unparseable JSON), feed the failure back so the NEXT attempt
            # self-corrects within this same call — instead of re-sending the identical
            # prompt and re-emitting the identical bad reply (which burned two more
            # 4-8s thinking calls and then lost the whole step). When the call itself
            # failed (cold-start 504, raw=""), leave messages unchanged and just retry.
            if raw:
                correction = (f"Your previous reply was rejected: {e}. "
                              "Reply with ONE corrected JSON action object only — no prose, no markdown.")
                if "index" in str(e) and valid_idx:
                    correction += f" Use ONLY these valid element indices that exist right now: {valid_idx}."
                messages = messages + [
                    {"role": "assistant", "content": raw[:1000]},
                    {"role": "user", "content": correction},
                ]
    raise last  # type: ignore[misc]


_VERIFY_SYSTEM = (
    "You are a STRICT QA reviewer for a web-automation agent. The agent claims its task is "
    "DONE. Decide whether it is TRULY complete and correct, judging ONLY against what the "
    "task actually asked — don't invent extra requirements, but don't let a half-done, "
    "given-up, or wrong result pass.\n"
    "Reply with EXACTLY ONE JSON object, no prose, no markdown:\n"
    "{\"complete\": true|false, \"reason\": \"<one short sentence>\", \"todo\": \"<if NOT "
    "complete: the single concrete next thing the agent should do>\"}\n\n"
    "Judge like this:\n"
    "- COLLECT/COMPILE N items → were enough actually collected (check the data summary)? "
    "If the task named a number and fewer were gathered, complete=false with todo='keep "
    "scrolling and recording until you reach N'.\n"
    "- A QUESTION → is the answer present and SPECIFIC (real values), not vague or "
    "'couldn't find' when it almost certainly exists on the page?\n"
    "- EXPORT/SAVE a file → was a file actually written (see the summary)?\n"
    "- If the agent clearly gave up, wandered off-task, or the answer is empty/placeholder "
    "→ complete=false.\n"
    "When the result genuinely satisfies the task, complete=true (don't nitpick)."
)


def verify_done(task: str, obs: dict, answer: str, data_summary: str, logs: list[dict]) -> dict:
    """Strict pre-`done` QA check. Returns {complete: bool, reason, todo}. On any failure
    it returns complete=True so a dead verifier endpoint never traps the agent."""
    user = (
        f"TASK: {task}\n\n"
        f"AGENT'S CLAIMED RESULT:\n{(answer or '').strip()[:1200]}\n\n"
        f"DATA COLLECTED: {data_summary}\n\n"
        f"CURRENT PAGE\nURL: {obs.get('url','')}\nTitle: {obs.get('title','')}\n\n"
        f"VISIBLE PAGE TEXT (truncated):\n{(obs.get('text') or '')[:1500]}\n\n"
        f"RECENT ACTIONS:\n{_history_block(logs)}\n\n"
        "Is the task truly complete and correct? Reply with the JSON object only."
    )
    for attempt in range(2):
        try:
            resp = _client().chat.completions.create(
                model=config.VLLM_MODEL,
                messages=[{"role": "system", "content": _VERIFY_SYSTEM},
                          {"role": "user", "content": user}],
                temperature=0.1,
                max_tokens=800,
                # Thinking OFF — like vision.py. This is a reliability-critical JSON verdict,
                # NOT the decide loop's brain; with thinking ON the <think> block sometimes
                # eats the whole budget and returns EMPTY content (no JSON). The compare-task-
                # to-result judgment doesn't need deep reasoning, and the short 'reason' field
                # carries the rationale.
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            d = _extract_json(resp.choices[0].message.content or "")
            return {
                "complete": bool(d.get("complete", True)),
                "reason": str(d.get("reason", "")).strip()[:300],
                "todo": str(d.get("todo", "")).strip()[:400],
            }
        except Exception as e:  # noqa: BLE001
            log.warning("verify_done failed (attempt %d/2): %s", attempt + 1, e)
    return {"complete": True, "reason": "verifier unavailable — accepting done", "todo": ""}
