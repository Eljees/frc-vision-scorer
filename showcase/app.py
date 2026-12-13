"""The Parallax showcase site: a read-only server over published bundles.

  GET /healthz             liveness (Railway healthcheck)
  GET /data/<path>         storage key site/<path>: JSON + field images, cached in
                           memory, strong ETag / 304, gzip for JSON
  GET /media/<path>        storage key media/<path>: replay videos + posters.
                           Local backend: the file itself, with HTTP Range (seeking).
                           S3 backend: 302 to a presigned URL, so video bytes go
                           bucket -> browser and never through this server.
  GET /download/events/<event>/matches/<match_key>.json
                           the same file as /data/events/<event>/matches/<match_key>.json,
                           as an attachment (parallax_<match_key>.json)
  GET /download/events/<event>.json
                           the whole event in one JSON file (event.json + every listed
                           team and match file), assembled here from those same
                           published files, as an attachment (parallax_<event>.json)
  GET /static/<path>       showcase/static/ (the frontend's files)
  GET <anything else>      showcase/static/index.html (History-API single-page app)

No processing, no uploads, no auth: every non-GET/HEAD request is a 405. The
publisher (scripts/publish_showcase.py) is the only writer, and it runs on the
machine that has the replays. Data contract: showcase/DATA.md.

Why the in-memory cache: in S3 mode every /data hit would otherwise be a bucket
GET. Bundles change only when someone publishes, so a short TTL (60 s) keeps the
site fresh after a publish while turning a burst of visitors into one bucket
read per file per minute. The gzip body is computed once per cached entry.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.staticfiles import StaticFiles

from showcase import config
from showcase.storage import check_key, content_type_for, from_settings

DATA_EXTS = (".json", ".jpg", ".png")
MEDIA_EXTS = (".mp4", ".jpg")
DATA_CACHE_CONTROL = "public, max-age=60"
# Media references in the published JSON carry ?v=<content hash> (DATA.md
# "Media"): a versioned URL never changes content, so it may be cached forever.
MEDIA_CACHE_IMMUTABLE = "public, max-age=31536000, immutable"
MEDIA_CACHE_UNVERSIONED = "public, max-age=300"
GZIP_MIN_BYTES = 512
# Event export (/download/events/<event>.json[?sections=...]). The wrapper points
# at the contract so a downloaded file explains itself.
EXPORT_SCHEMA = "parallax.showcase.event_export"
EXPORT_CONTRACT = "https://github.com/Paradox2102/frc-vision-scorer/blob/main/showcase/DATA.md"
EXPORT_SECTIONS = (
    "summary",
    "shooting",
    "auto",
    "heatmaps",
    "defense",
    "announcer",
    "archetypes",
    "matches",
)
_EVENT_BASE_KEYS = (
    "schema", "version", "event_key", "name", "year", "city",
    "start_date", "end_date", "generated_at", "field", "stats",
)
_TEAM_ROW_SUMMARY_KEYS = (
    "team_number", "n_matches", "coverage", "avg_speed_mps", "max_sustained_mps",
    "moving_frac", "cycles_per_min", "def_s_per_match", "opp_side_frac",
    "points_per_match", "shots_per_match", "peak_fire_rate_bps", "role_profile",
    "intake_balls_per_match", "low_data",
)
_TEAM_ROW_SHOOTING_KEYS = (
    "points_per_match", "shots_per_match", "peak_fire_rate_bps",
    "role_profile", "intake_balls_per_match",
)
# An event is ~200 small bucket GETs: a few at a time keeps one export quick
# without letting one visitor open dozens of bucket connections.
EXPORT_WORKERS = 8
EXPORT_LOCKS_MAX = 256
# Download keys are single path segments that also go into a filename.
SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9_-]+$")

PLACEHOLDER_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Parallax</title><meta name="viewport" content="width=device-width,initial-scale=1">
</head><body><h1>Parallax</h1><p>The site is being built. Data: <a href="/data/index.json">
/data/index.json</a></p></body></html>"""


# ----------------------------------------------------------------- caches
class DataCache:
    """TTL + LRU cache of /data objects, bounded by total bytes. Misses (None)
    are cached too, so a bad link cannot hammer the bucket."""

    def __init__(self, ttl_s: float, max_bytes: int, max_entries: int = 2048):
        self.ttl_s, self.max_bytes, self.max_entries = ttl_s, max_bytes, max_entries
        self._d: "OrderedDict[str, tuple]" = OrderedDict()   # key -> (t, entry|None, size)
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str):
        """(hit, entry) — hit False when absent or expired."""
        with self._lock:
            v = self._d.get(key)
            if v is None or time.monotonic() - v[0] > self.ttl_s:
                return False, None
            self._d.move_to_end(key)
            return True, v[1]

    def put(self, key: str, entry: Optional[dict]) -> None:
        # An event export keeps only "gz" (no "body"): count whatever is held.
        size = 64 + (len(entry.get("body") or b"") + len(entry.get("gz") or b"") if entry else 0)
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._d.pop(key, None)
            if old:
                self._bytes -= old[2]
            self._d[key] = (time.monotonic(), entry, size)
            self._bytes += size
            while self._d and (self._bytes > self.max_bytes or len(self._d) > self.max_entries):
                _, (_, _, s) = self._d.popitem(last=False)
                self._bytes -= s

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._bytes = 0


class PresignCache:
    """key -> presigned URL, reused for the first half of its lifetime."""

    def __init__(self, ttl_s: int):
        self.ttl_s = int(ttl_s)
        self._d: dict = {}
        self._lock = threading.Lock()

    def get(self, key: str, sign) -> tuple:
        """(url, seconds it stays valid at least) — signs anew past half-life."""
        now = time.time()
        with self._lock:
            hit = self._d.get(key)
            if hit and hit[1] - now > self.ttl_s / 2:
                return hit[0], int(hit[1] - now - self.ttl_s / 2)
        url = sign(key, self.ttl_s)
        with self._lock:
            if len(self._d) > 4096:
                self._d.clear()
            self._d[key] = (url, now + self.ttl_s)
        return url, int(self.ttl_s / 2)


def make_entry(body: bytes, key: str) -> dict:
    ctype = content_type_for(key)
    entry = {"body": body, "etag": '"' + hashlib.sha256(body).hexdigest()[:32] + '"',
             "content_type": ctype, "gz": None}
    if ctype == "application/json" and len(body) >= GZIP_MIN_BYTES:
        entry["gz"] = gzip.compress(body, compresslevel=6, mtime=0)
    return entry


def make_export_entry(body: bytes) -> dict:
    """An assembled event export: ETag over the JSON, but only the gzip bytes
    are kept (an event is megabytes of JSON; gzip is ~10x smaller)."""
    return {"body": None, "gz": gzip.compress(body, compresslevel=6, mtime=0),
            "etag": '"' + hashlib.sha256(body).hexdigest()[:32] + '"',
            "content_type": "application/json"}


def safe_segment(v) -> Optional[str]:
    """``v`` as a single safe key segment (event key, match key, team number),
    else None. Team numbers arrive as ints from event.json."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        v = str(v)
    return v if isinstance(v, str) and SAFE_SEGMENT.match(v) else None


def parse_json(body: Optional[bytes]):
    """Parsed JSON, or None when absent or not valid JSON."""
    if body is None:
        return None
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None


def parse_export_sections(raw_values: list) -> Optional[tuple]:
    """Parse ``?sections=...`` values into a canonical tuple of section names,
    or None for the full event export (empty, omitted, ``all``, or every section).
    Raises ValueError naming any unknown section."""
    tokens = []
    for raw in raw_values or ():
        for part in str(raw).split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens:
        return None
    valid = set(EXPORT_SECTIONS) | {"all"}
    bad = list(dict.fromkeys(t for t in tokens if t not in valid))
    if bad:
        raise ValueError(f"unknown section(s): {', '.join(bad)}; valid: {', '.join(EXPORT_SECTIONS)}")
    if "all" in tokens:
        return None
    selected = tuple(s for s in EXPORT_SECTIONS if s in tokens)
    return None if selected == EXPORT_SECTIONS else selected


def export_attachment_name(event_key: str, sections: Optional[tuple]) -> str:
    if not sections:
        return event_key
    suffix = "-".join(sections) if len(sections) <= 3 else "selected"
    return f"{event_key}_{suffix}"


def _filter_team_summary(row: dict, sel: set) -> dict:
    out = {}
    for k in ("team_number", "n_matches"):
        if k in row:
            out[k] = row[k]
    if "summary" in sel:
        for k in _TEAM_ROW_SUMMARY_KEYS:
            if k in row:
                out[k] = row[k]
    if "shooting" in sel:
        for k in _TEAM_ROW_SHOOTING_KEYS:
            if k in row:
                out[k] = row[k]
    if "defense" in sel:
        for k in ("def_s_per_match", "opp_side_frac", "defense"):
            if k in row:
                out[k] = row[k]
    if "announcer" in sel and "announcer" in row:
        out["announcer"] = row["announcer"]
    if "archetypes" in sel and "archetype" in row:
        out["archetype"] = row["archetype"]
    return out


def _filter_event_doc(event: dict, sel: set) -> dict:
    out = {k: event[k] for k in _EVENT_BASE_KEYS if k in event}
    if ("summary" in sel or "matches" in sel) and "matches" in event:
        out["matches"] = event["matches"]
    if "summary" in sel and "leaders" in event:
        out["leaders"] = event["leaders"]
    if "shooting" in sel and "maps" in event:
        out["maps"] = event["maps"]
    if "archetypes" in sel and "archetypes" in event:
        out["archetypes"] = event["archetypes"]
    if "defense" in sel and "defense" in event:
        out["defense"] = event["defense"]
    if "announcer" in sel and "announcer" in event:
        out["announcer"] = event["announcer"]
    if isinstance(event.get("teams"), list) and (sel - {"matches"}):
        out["teams"] = [_filter_team_summary(r, sel) if isinstance(r, dict) else r
                        for r in event["teams"]]
    return out


def _filter_team_doc(tdoc: dict, sel: set) -> dict:
    out = {k: tdoc[k] for k in ("schema", "version", "event_key", "team_number", "generated_at")
           if k in tdoc}
    if isinstance(tdoc.get("summary"), dict):
        out["summary"] = _filter_team_summary(tdoc["summary"], sel)
    if "summary" in sel:
        for k in ("ranks", "n_ranked", "matches", "facts", "photos", "highlights"):
            if k in tdoc:
                out[k] = tdoc[k]
    if "auto" in sel and "auto" in tdoc:
        out["auto"] = tdoc["auto"]
    if "heatmaps" in sel and "heat" in tdoc:
        out["heat"] = tdoc["heat"]
    if "shooting" in sel and "shooting" in tdoc:
        out["shooting"] = tdoc["shooting"]
    if "defense" in sel and "defense" in tdoc:
        out["defense"] = tdoc["defense"]
    if "announcer" in sel and "announcer" in tdoc:
        out["announcer"] = tdoc["announcer"]
    return out


def _filter_match_doc(mdoc: dict, sel: set) -> dict:
    if "matches" in sel:
        return mdoc
    out = {k: mdoc[k] for k in ("schema", "version", "event_key", "match_key", "label",
                                "generated_at", "alliances") if k in mdoc}
    if "shooting" in sel and "shots" in mdoc:
        out["shots"] = mdoc["shots"]
    return out


def etag_matches(header: Optional[str], etag: str) -> bool:
    if not header:
        return False
    if header.strip() == "*":
        return True
    tags = [t.strip() for t in header.split(",")]
    return etag in tags or f"W/{etag}" in tags


# ----------------------------------------------------------------- headers
def csp(settings) -> str:
    media = settings.media_origin()
    extra = f" {media}" if media else ""
    return "; ".join([
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        f"img-src 'self' data: https://i.ytimg.com{extra}",
        f"media-src 'self' blob:{extra}",
        f"connect-src 'self'{extra}",
        "font-src 'self' data:",
        "frame-src https://www.youtube-nocookie.com",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ])


class _Static(StaticFiles):
    """StaticFiles that answers 404 (not a 500) while the folder does not exist
    yet: the frontend may be added after the server starts."""

    async def __call__(self, scope, receive, send):
        if not Path(self.directory).is_dir():
            return await _not_found()(scope, receive, send)
        await super().__call__(scope, receive, send)


def _not_found(what: str = "not found") -> JSONResponse:
    return JSONResponse({"error": what}, status_code=404,
                        headers={"Cache-Control": "public, max-age=30"})


# ----------------------------------------------------------------- app
def create_app(settings=None, storage=None, static_dir: Optional[Path] = None) -> FastAPI:
    settings = settings or config.load()
    storage = storage or from_settings(settings)
    static_dir = Path(static_dir or config.STATIC_DIR)
    data_cache = DataCache(settings.data_cache_ttl_s, settings.data_cache_max_mb << 20)
    presigns = PresignCache(settings.presign_ttl_s)
    policy = csp(settings)

    app = FastAPI(title="Parallax showcase", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings, app.state.storage, app.state.data_cache = settings, storage, data_cache

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            resp = JSONResponse({"error": "method not allowed"}, status_code=405,
                                headers={"Allow": "GET, HEAD"})
        else:
            resp = await call_next(request)
        h = resp.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        h.setdefault("X-Frame-Options", "DENY")
        h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        h.setdefault("Content-Security-Policy", policy)
        if request.url.path.startswith("/static/"):
            h["Cache-Control"] = "no-cache"
        return resp

    @app.api_route("/healthz", methods=["GET", "HEAD"])
    def healthz():
        return JSONResponse({"ok": True, "backend": storage.backend},
                            headers={"Cache-Control": "no-store"})

    def cached_data(key: str) -> Optional[dict]:
        """The /data entry for a checked storage key (None = missing), via the cache."""
        hit, entry = data_cache.get(key)
        if not hit:
            body = storage.get_bytes(key)
            entry = make_entry(body, key) if body is not None else None
            data_cache.put(key, entry)
        return entry

    def serve_entry(entry: dict, request: Request, extra: Optional[dict] = None) -> Response:
        headers = {"ETag": entry["etag"], "Cache-Control": DATA_CACHE_CONTROL,
                   "Vary": "Accept-Encoding", **(extra or {})}
        if etag_matches(request.headers.get("if-none-match"), entry["etag"]):
            return Response(status_code=304, headers=headers)
        body, gz = entry.get("body"), entry.get("gz")
        if gz is not None and "gzip" in request.headers.get("accept-encoding", "").lower():
            body = gz
            headers["Content-Encoding"] = "gzip"
        elif body is None:               # an export keeps only its gzip bytes
            body = gzip.decompress(gz)
        return Response(body, media_type=entry["content_type"], headers=headers)

    @app.api_route("/data/{path:path}", methods=["GET", "HEAD"])
    def data(path: str, request: Request):
        if not path.lower().endswith(DATA_EXTS):
            return _not_found()
        try:
            key = check_key("site/" + path)
        except ValueError:
            return _not_found()
        entry = cached_data(key)
        if entry is None:
            return _not_found()
        return serve_entry(entry, request)

    def attachment(name: str) -> dict:
        return {"Content-Disposition": f'attachment; filename="parallax_{name}.json"'}

    def event_file(event_key, kind: Optional[str] = None, name=None) -> Optional[str]:
        """Storage key of site/events/<event>/event.json, or of
        site/events/<event>/<kind>/<name>.json; None when a key is unsafe."""
        ev = safe_segment(event_key)
        rel = "event.json"
        if kind:
            n = safe_segment(name)
            rel = f"{kind}/{n}.json" if n else None
        if ev is None or rel is None:
            return None
        try:
            return check_key(f"site/events/{ev}/{rel}")
        except ValueError:
            return None

    @app.api_route("/download/events/{event_key}/matches/{match_key}.json", methods=["GET", "HEAD"])
    def download_match(event_key: str, match_key: str, request: Request):
        key = event_file(event_key, "matches", match_key)
        if key is None:
            return _not_found()
        entry = cached_data(key)
        if entry is None:
            return _not_found()
        return serve_entry(entry, request, attachment(match_key))

    # ---- event export
    export_locks: dict = {}
    export_locks_guard = threading.Lock()

    def export_lock(event_key: str) -> threading.Lock:
        with export_locks_guard:
            if len(export_locks) >= EXPORT_LOCKS_MAX:
                # Bounded: unknown keys from probes must not grow this forever.
                # Dropping an idle lock costs at most one duplicate assembly.
                for k in [k for k, lk in export_locks.items() if not lk.locked()]:
                    del export_locks[k]
            return export_locks.setdefault(event_key, threading.Lock())

    def read_part(key: str):
        """A published JSON file, parsed (None = missing/invalid). Uses a cached
        /data entry when there is one but never adds one: an export touching
        ~200 files would otherwise evict the entries hot visitors need."""
        hit, entry = data_cache.get(key)
        if hit:
            return parse_json(entry["body"]) if entry else None
        return parse_json(storage.get_bytes(key))

    def assemble_export(event_key: str, sections: Optional[tuple] = None) -> Optional[bytes]:
        event = read_part(event_file(event_key))
        if not isinstance(event, dict):
            return None

        def listed(kind: str, field: str) -> list:
            # The lists come from event.json itself (never a bucket listing);
            # an odd row or an unsafe key is skipped, not an error.
            rows = event.get(kind) if isinstance(event.get(kind), list) else []
            keys = [event_file(event_key, kind, r.get(field)) for r in rows if isinstance(r, dict)]
            return list(dict.fromkeys(k for k in keys if k))      # drop repeats, keep order

        sel = set(sections) if sections else None
        need_teams = sel is None or bool(sel & {"summary", "shooting", "auto", "heatmaps",
                                                "defense", "announcer"})
        need_matches = sel is None or bool(sel & {"matches", "shooting"})
        team_keys = listed("teams", "team_number") if need_teams else []
        match_keys = listed("matches", "match_key") if need_matches else []
        keys = team_keys + match_keys
        parts: dict = {}
        if keys:
            with ThreadPoolExecutor(max_workers=EXPORT_WORKERS) as pool:
                parts = dict(zip(keys, pool.map(read_part, keys)))   # map keeps order

        def pick(ks: list) -> list:      # a listed part that is missing/invalid is skipped
            return [parts[k] for k in ks if parts.get(k) is not None]

        if sel is None:
            doc = {"schema": EXPORT_SCHEMA, "version": 1, "event_key": event_key,
                   "contract": EXPORT_CONTRACT, "event": event,
                   "teams": pick(team_keys), "matches": pick(match_keys)}
        else:
            doc = {"schema": EXPORT_SCHEMA, "version": 1, "event_key": event_key,
                   "sections": list(sections), "contract": EXPORT_CONTRACT,
                   "event": _filter_event_doc(event, sel)}
            if need_teams:
                doc["teams"] = [_filter_team_doc(t, sel) if isinstance(t, dict) else t
                                for t in pick(team_keys)]
            if need_matches:
                doc["matches"] = [_filter_match_doc(m, sel) if isinstance(m, dict) else m
                                  for m in pick(match_keys)]
        return json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def cached_export(event_key: str, sections: Optional[tuple] = None) -> Optional[dict]:
        ckey = f"export:{event_key}" + (":" + ",".join(sections) if sections else "")
        hit, entry = data_cache.get(ckey)
        if hit:
            return entry
        # One assembly per event+sections at a time: a burst of first requests waits
        # for the first one's result instead of each reading the whole event.
        with export_lock(ckey):
            hit, entry = data_cache.get(ckey)
            if hit:
                return entry
            body = assemble_export(event_key, sections)
            entry = make_export_entry(body) if body is not None else None
            data_cache.put(ckey, entry)  # too big for the cache: served, just not kept
            return entry

    @app.api_route("/download/events/{event_key}.json", methods=["GET", "HEAD"])
    def download_event(event_key: str, request: Request):
        if event_file(event_key) is None:
            return _not_found()
        try:
            sections = parse_export_sections(request.query_params.getlist("sections"))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400,
                                headers={"Cache-Control": "no-store"})
        entry = cached_export(event_key, sections)
        if entry is None:
            return _not_found()
        return serve_entry(entry, request, attachment(export_attachment_name(event_key, sections)))

    @app.api_route("/media/{path:path}", methods=["GET", "HEAD"])
    def media(path: str, request: Request):
        # ``path`` never includes the query string: ?v= only picks the cache policy.
        cache = (MEDIA_CACHE_IMMUTABLE if request.query_params.get("v")
                 else MEDIA_CACHE_UNVERSIONED)
        if not path.lower().endswith(MEDIA_EXTS):
            return _not_found()
        try:
            key = check_key("media/" + path)
        except ValueError:
            return _not_found()
        if storage.backend == "local":
            p = storage.local_path(key)
            if p is None:
                return _not_found()
            return FileResponse(p, media_type=content_type_for(key),
                                headers={"Cache-Control": cache})
        hit, known = data_cache.get("exists:" + key)
        if not hit:
            known = {"body": b"", "gz": None} if storage.exists(key) else None
            data_cache.put("exists:" + key, known)
        if known is None:
            return _not_found()
        url, valid_s = presigns.get(key, storage.presigned_get)
        return RedirectResponse(url, status_code=302, headers={
            "Cache-Control": f"private, max-age={max(0, min(valid_s, 3600))}"})

    app.mount("/static", _Static(directory=static_dir, check_dir=False), name="static")

    def index_response():
        idx = static_dir / "index.html"
        headers = {"Cache-Control": "no-cache"}
        if idx.is_file():
            return FileResponse(idx, media_type="text/html; charset=utf-8", headers=headers)
        return HTMLResponse(PLACEHOLDER_HTML, headers=headers)

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"])
    def spa(full_path: str):
        # A top-level file the frontend ships (favicon.ico, robots.txt) is served
        # as itself; every other path is a client-side route.
        if full_path and "/" not in full_path and "." in full_path:
            try:
                p = (static_dir / check_key(full_path)).resolve()
            except ValueError:
                p = None
            if p is not None and static_dir.resolve() in p.parents and p.is_file():
                return FileResponse(p, headers={"Cache-Control": "public, max-age=3600"})
        # No client-side route has a dot in its last segment (event keys, match
        # keys and team numbers never do), so a missing file-looking path is a
        # real 404 rather than a 200 page for every /wp-login.php probe.
        if "." in full_path.rsplit("/", 1)[-1]:
            return _not_found()
        return index_response()

    return app


app = create_app()


if __name__ == "__main__":       # local: python -m showcase.app
    import uvicorn
    uvicorn.run("showcase.app:app", host="127.0.0.1", port=config.load().port,
                proxy_headers=True)
