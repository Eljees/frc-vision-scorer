"""Loopback UI for both the desktop window and headless browser mode."""

from __future__ import annotations

import errno
import json
import secrets
import signal
import subprocess
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from web.version import VERSION

from .config import DEFAULTS, MAX_JOBS, PROFILES, WEB_PORT, detect, settings
from .reports import replay_references
from .runtime import listening


class LauncherServer(ThreadingHTTPServer):
    def __init__(self, runtime, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.runtime = runtime
        self.token = secrets.token_urlsafe(32)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}/#{self.token}"
        self.worker = None
        self.browser = False
        self.ready = False
        self.report_title = ""
        self.update_notice = ""
        self.quit = threading.Event()

    def api(self, action, data):
        r = self.runtime
        with r.lock:
            if action == "status":
                running = not r.task and r.running()
                self.ready = bool(running and (self.ready or listening(r.port)))
                return {
                    "task": r.task,
                    "message": r.message,
                    "report": r.report,
                    "report_title": self.report_title,
                    "running": running,
                    "port": r.port if running else None,
                    "ready": self.ready,
                    "available": r.available,
                    "updated": r.updated,
                    "update_notice": self.update_notice,
                }
            if action == "load":
                return {
                    "version": VERSION,
                    "browser": self.browser,
                    "defaults": DEFAULTS,
                    "max_jobs": MAX_JOBS,
                    "settings": r.store.load(),
                    "profiles": {k: v.label for k, v in PROFILES.items()},
                    "references": r.references,
                    "replays": replay_references(r.store.root),
                }
            if r.updated and action != "quit":
                raise ValueError("Reopen the launcher to use the new release.")
            cfg = settings(
                {}
                if action in ("stop", "quit", "updates", "update")
                else data.get("settings")
            )
            if (
                action in ("preview", "save", "start")
                and cfg["port"] == self.server_port
            ):
                raise ValueError(
                    "The launcher is using that port. Choose another scorer port."
                )
            if action == "preview":
                return r.plan(cfg)
            if r.task:
                raise ValueError("Wait for the current operation to finish.")
            if action == "save":
                r.store.save(cfg, data.get("keys", {}))
                return r.plan(cfg)
            if action == "quit":
                if r.running():
                    raise ValueError("Stop Parallax first.")
                self.quit.set()
                return {}
            if action == "start":
                self.ready = False
                r.start(cfg)
                return {}
            if r.running() and action != "stop":
                raise ValueError("Stop the server first.")
            if action == "update" and data.get("version") != r.available:
                raise ValueError("Check for updates again before installing.")
            if action in ("apply", "clear"):
                if action == "apply":
                    r.use_benchmark(cfg)
                else:
                    r.clear_benchmark()
                return r.plan(cfg)

            def rescan():
                r.hw = detect()
                r.message = "Hardware refreshed."

            tasks = {
                "updates": r.check_update,
                "update": r.update,
                "stop": r.stop,
                "rescan": rescan,
                "install": lambda: r.install(cfg),
                "repair": lambda: r.install(cfg, repair=True),
                "doctor": lambda: r.check(cfg),
                "models": lambda: r.check(cfg, True),
                "benchmark": lambda: r.benchmark(cfg),
            }
            if action not in tasks:
                raise ValueError("Unknown operation.")

            self.run_task(action, tasks[action], cfg["runtime"])
            return {}

    def startup(self):
        """Run once per launcher process, never on page reload or a scorer start."""
        r = self.runtime
        with r.lock:
            policy = r.store.load()["startup_updates"]
            if policy == "manual" or self.worker or r.running():
                return

            def check():
                r.check_update()
                if policy == "install" and r.available:
                    with r.lock:
                        r.task = "update"
                    r.update()

            self.run_task("updates", check)

    def run_task(self, action, task, runtime=""):
        """Caller holds the runtime lock until the worker has been registered."""
        r = self.runtime

        def work():
            try:
                task()
            except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
                r.message = str(exc)
            finally:
                with r.lock:
                    if action in ("updates", "update") and not r.updated:
                        self.update_notice = r.message
                    r.task = ""

        if action in ("updates", "update"):
            self.update_notice = ""
        r.task, r.message, r.report = action, "", []
        title = {
            "doctor": "Diagnostics",
            "models": "Model checks",
            "benchmark": "Benchmark",
        }.get(action, "Results")
        self.report_title = f"{title} · {runtime.capitalize()}" if runtime else title
        self.worker = threading.Thread(target=work)
        self.worker.start()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, content, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        root = self.server.runtime.store.root
        ui = Path(__file__).parent
        files = {
            "/": (ui / "index.html", "text/html; charset=utf-8"),
            "/launcher.js": (ui / "launcher.js", "text/javascript; charset=utf-8"),
            "/launcher.css": (ui / "launcher.css", "text/css"),
            "/logo.svg": (
                root / "web/static/brand/wordmark-header.svg",
                "image/svg+xml",
            ),
            "/favicon.ico": (root / "web/static/brand/favicon.ico", "image/x-icon"),
            "/field.jpg": (root / "docs/blog/img/hud_casnd_qm14.jpg", "image/jpeg"),
        }
        if self.headers.get("Host") != self.server.host or self.path not in files:
            return self.send_error(404)
        path, mime = files[self.path]
        self.reply(path.read_bytes(), mime)

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or self.headers.get("X-Launcher") != self.server.token
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise TypeError("Expected a JSON object.")
            result = self.server.api(self.path.removeprefix("/"), data)
            self.reply(json.dumps(result).encode())
        except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
            self.reply(json.dumps({"error": str(exc)}).encode(), status=400)


def bind_launcher(runtime, port, scorer_port):
    """Bind the actual socket, avoiding races between probing and starting."""
    reserved = (scorer_port, 8105)
    if port is not None:
        if port and not 1024 <= port <= 65535:
            raise ValueError(
                "Use a launcher port from 1024 to 65535, or 0 for automatic."
            )
        if port in reserved:
            raise ValueError(
                "The scorer or local judge uses that port. Choose another launcher port."
            )
    preferred = WEB_PORT if port is None else port
    if preferred and preferred not in reserved:
        try:
            return LauncherServer(runtime, preferred)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            if port is not None:
                raise ValueError(
                    f"Launcher port {port} is busy. Try ./parallax web --port 0."
                ) from exc
    server = LauncherServer(runtime)
    if server.server_port in reserved:
        # Hold the conflicting ephemeral port until the OS assigns another.
        with server:
            return LauncherServer(runtime)
    return server


def connection_help(server, scorer_port):
    ui = server.server_port
    return (
        f"Parallax Launcher {VERSION} on port {ui} · Scorer on port {scorer_port}\n"
        "Keep this process running. Press Ctrl+C to stop the launcher and its scorer.\n\n"
        "For SSH, run this in another terminal on your computer. Replace USER@HOST "
        "with your SSH destination and include any connection options you normally use.\n"
        f"  ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:{ui}:127.0.0.1:{ui} "
        f"-L 127.0.0.1:{scorer_port}:127.0.0.1:{scorer_port} USER@HOST\n\n"
        f"Open this private link in your browser\n{server.url}"
    )


def serve(runtime, desktop, port=None):
    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    scorer_port = runtime.store.load()["port"]
    with bind_launcher(runtime, 0 if desktop else port, scorer_port) as server:
        server.startup()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            if desktop:
                from .desktop import open_window

                if open_window(server.url):
                    return
            server.browser = True
            if desktop:
                webbrowser.open(server.url)
            print(connection_help(server, scorer_port), flush=True)
            server.quit.wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            if server.worker:
                server.worker.join()
            runtime.stop()
