"""Desktop window, Uvicorn web server, and CLI entrypoint for jav-sub."""

from __future__ import annotations

import faulthandler
import json
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.paths import WorkspaceInstanceLock, default_paths  # noqa: E402
from core.settings import SettingsManager  # noqa: E402

RESTART_FOR_UPDATE_EXIT_CODE = 42
CLI_SUBCOMMANDS = frozenset({"run", "doctor", "config"})


def _pick_server_port(preferred: int) -> int:
    for port in range(preferred, preferred + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _configure_process_logging(logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    log_file = logs_dir / f"app-{pid}.log"
    fault_file = logs_dir / f"app-{pid}-fault.log"
    try:
        fault_fh = fault_file.open("a", encoding="utf-8")
        faulthandler.enable(file=fault_fh)
    except OSError:
        pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8")],
    )


def _hide_console_window_if_requested(keep_console: bool) -> None:
    if keep_console or os.name != "nt":
        return
    try:
        import ctypes

        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 0)
    except Exception:
        pass


def _stream_is_usable(stream: object | None) -> bool:
    if stream is None:
        return False
    try:
        fd = stream.fileno()  # type: ignore[attr-defined]
    except Exception:
        return True
    if fd < 0:
        return False
    try:
        os.fstat(fd)
    except OSError:
        return False
    return True


def _configure_utf8_stdio() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    if not _stream_is_usable(sys.stdout):
        sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
    if not _stream_is_usable(sys.stderr):
        sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0] in CLI_SUBCOMMANDS:
        from cli import run_cli

        return run_cli(args)

    keep_console = "--keep-console" in args
    headless_server = "--no-window" in args

    paths = default_paths()
    paths.ensure_runtime_dirs()
    _configure_process_logging(paths.logs_dir)

    instance_lock = WorkspaceInstanceLock(paths)
    instance_lock.acquire()

    restart_for_update = threading.Event()
    settings = SettingsManager(paths)
    snap = settings.current()
    port = _pick_server_port(int(snap.get("JAV_SUB_PORT", 2233)))
    url = f"http://127.0.0.1:{port}"

    import uvicorn
    from web.app import create_app

    app = create_app(
        paths=paths,
        settings=settings,
        instance_lock=instance_lock,
        on_restart_for_update=restart_for_update.set,
    )

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, name="uvicorn-server", daemon=True)
    srv_thread.start()

    deadline = time.monotonic() + 15.0
    while not server.started and srv_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        instance_lock.release()
        try:
            print("启动本地控制台服务失败，请查看 logs/ 日志。", file=sys.stderr, flush=True)
        except OSError:
            pass
        return 1

    try:
        print(f"jav-sub 已启动: {url}", flush=True)
    except OSError:
        logging.getLogger(__name__).debug("Stdout unavailable while printing startup URL: %s", url)

    window_ref: list[object] = []

    def _watch_update_restart() -> None:
        restart_for_update.wait()
        server.should_exit = True
        if window_ref:
            try:
                window_ref[0].destroy()  # type: ignore[attr-defined]
            except Exception:
                pass

    threading.Thread(target=_watch_update_restart, daemon=True).start()

    try:
        if headless_server:
            while srv_thread.is_alive() and not server.should_exit:
                time.sleep(0.25)
        else:
            try:
                import webview
                from webview.dom import DOMEventHandler

                icon_path = paths.root / "src" / "assets" / "images" / "icon.ico"

                class _WindowApi:
                    def set_title(self, title: str) -> None:
                        cleaned = str(title or "jav-sub").strip() or "jav-sub"
                        win.set_title(cleaned[:120])

                win = webview.create_window(
                    "jav-sub",
                    url,
                    width=1180,
                    height=780,
                    min_size=(940, 620),
                    js_api=_WindowApi(),
                )

                def _bind_native_drop() -> None:
                    def _on_drop(ev: dict[str, object]) -> None:
                        dt = ev.get("dataTransfer")
                        files = dt.get("files") if isinstance(dt, dict) else None
                        dropped = [
                            str(f.get("pywebviewFullPath") or "").strip()
                            for f in (files or [])
                            if isinstance(f, dict) and f.get("pywebviewFullPath")
                        ]
                        if dropped:
                            payload = json.dumps(dropped, ensure_ascii=False)
                            win.evaluate_js(
                                f"window.__javSubHandleNativeDrop && window.__javSubHandleNativeDrop({payload})"
                            )

                    try:
                        win.dom.document.events.drop += DOMEventHandler(
                            _on_drop,
                            prevent_default=True,
                            stop_propagation=True,
                        )
                    except Exception:
                        logging.getLogger(__name__).debug("Failed to bind native drop handler", exc_info=True)

                win.events.loaded += _bind_native_drop
                window_ref.append(win)
                _hide_console_window_if_requested(keep_console)
                webview.start(icon=str(icon_path) if icon_path.is_file() else None)
            except Exception as exc:
                logging.getLogger(__name__).warning("pywebview unavailable (%s); opening browser", exc)
                webbrowser.open(url)
                while srv_thread.is_alive() and not server.should_exit:
                    time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        srv_thread.join(timeout=6.0)
        try:
            app.state.runtime.shutdown()
        except Exception:
            pass
        preserved = getattr(app.state.runtime, "preserved_job_ids", None)
        instance_lock.release(preserve_job_ids=preserved or set(), sweep_tmp=preserved is not None)

    return RESTART_FOR_UPDATE_EXIT_CODE if restart_for_update.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
