"""Desktop launcher for the Omniscan3D trimmer (macOS, Windows, Linux).

Flow: pick one or more CSVs → concatenate if needed → a button starts the
Dash server and opens the default browser. Heavy imports (Dash, PyArrow,
Datashader) wait until that button is pressed so the file picker appears
immediately.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import traceback
import webbrowser
from pathlib import Path
from typing import Optional

from .combine import CombineError, CombineResult, combine_csvs, sort_csv_paths

APP_NAME = "Omniscan3D Trimmer"
DEFAULT_PORT = 8050


def _config_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "omniscan3d-trimmer"
    return Path.home() / ".config" / "omniscan3d-trimmer"


CONFIG_DIR = _config_dir()
CONFIG_PATH = CONFIG_DIR / "launcher.json"


def _fmt_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{n} B"


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m, s = m // 60, m % 60, s
    return f"{h}h {m:02d}m {s:02d}s"


def _load_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_config(cfg: dict) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except OSError:
        pass


def _last_dir() -> str:
    cfg = _load_config()
    raw = cfg.get("last_dir")
    if raw:
        p = Path(raw)
        if p.is_dir():
            return str(p)
    downloads = Path.home() / "Downloads"
    return str(downloads if downloads.is_dir() else Path.home())


def _remember_dir(path: Path) -> None:
    parent = path if path.is_dir() else path.parent
    cfg = _load_config()
    cfg["last_dir"] = str(parent)
    _save_config(cfg)


def _free_port(preferred: int = DEFAULT_PORT) -> int:
    for port in range(preferred, preferred + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No free port found in 8050–8079.")


def _argv_csvs(argv: list[str]) -> list[Path]:
    """CSV paths from argv, ignoring macOS Launch Services `-psn_…` tokens."""
    out: list[Path] = []
    for raw in argv[1:]:
        if raw.startswith("-psn_") or raw.startswith("-"):
            continue
        p = Path(raw)
        if p.suffix.lower() == ".csv" and p.is_file():
            out.append(p)
    return out


class Launcher:
    def __init__(self, initial_paths: Optional[list[Path]] = None) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        self.tk = tk
        self.filedialog = filedialog
        self.messagebox = messagebox

        self.root = tk.Tk()
        self.root.title(APP_NAME)
        self.root.minsize(520, 360)
        self.root.geometry("580x420")
        self._center()

        self.csv_path: Optional[Path] = None
        self.sources: tuple[Path, ...] = ()
        self.server = None
        self.server_url: Optional[str] = None
        self._busy = False
        self._last_progress_ui = 0.0

        self._status = tk.StringVar(value="Choose one or more Omniscan3D CSV files to begin.")
        self._detail = tk.StringVar(value="")
        self._progress = tk.DoubleVar(value=0.0)

        pad = {"padx": 16, "pady": 4}
        header = ttk.Frame(self.root)
        header.pack(fill="x", **pad)
        ttk.Label(header, text=APP_NAME, font=("Helvetica", 18, "bold")).pack(anchor="w")
        ttk.Label(
            header,
            text="Combine survey CSVs, then open the trimmer in your browser.",
        ).pack(anchor="w")

        btns = ttk.Frame(self.root)
        btns.pack(fill="x", **pad)
        self.choose_btn = ttk.Button(btns, text="Choose CSV Files…", command=self._choose)
        self.choose_btn.pack(side="left")
        self.launch_btn = ttk.Button(
            btns, text="Open in Browser", command=self._launch, state="disabled"
        )
        self.launch_btn.pack(side="right")

        ttk.Label(self.root, text="Selected files").pack(anchor="w", padx=16)
        list_frame = ttk.Frame(self.root)
        list_frame.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        self.file_list = tk.Listbox(list_frame, height=8, activestyle="none")
        scroll = ttk.Scrollbar(list_frame, command=self.file_list.yview)
        self.file_list.configure(yscrollcommand=scroll.set)
        self.file_list.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.bar = ttk.Progressbar(
            self.root, variable=self._progress, maximum=1.0, mode="determinate"
        )
        self.bar.pack(fill="x", padx=16, pady=(0, 4))

        ttk.Label(self.root, textvariable=self._status, wraplength=540).pack(
            anchor="w", padx=16
        )
        ttk.Label(self.root, textvariable=self._detail, wraplength=540).pack(
            anchor="w", padx=16, pady=(0, 12)
        )

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            self.root.createcommand("tk::mac::Quit", self._on_close)
        except tk.TclError:
            pass
        try:
            self.root.createcommand(
                "tkAboutDialog",
                lambda: messagebox.showinfo(
                    APP_NAME,
                    "Interactive trimmer for Omniscan3D point-cloud CSVs.",
                ),
            )
        except tk.TclError:
            pass

        self.root.after(50, lambda: self._boot(initial_paths or []))

    def _center(self) -> None:
        self.root.update_idletasks()
        w, h = 580, 420
        x = max(0, (self.root.winfo_screenwidth() - w) // 2)
        y = max(0, (self.root.winfo_screenheight() - h) // 3)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _boot(self, initial: list[Path]) -> None:
        if initial:
            self._begin_combine(initial)
            return
        self._choose()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.choose_btn.configure(state="disabled" if busy or self.server else "normal")
        ready = self.csv_path is not None and not busy
        self.launch_btn.configure(state="normal" if ready else "disabled")

    def _choose(self) -> None:
        if self._busy or self.server is not None:
            return
        paths = self.filedialog.askopenfilenames(
            parent=self.root,
            title="Choose Omniscan3D CSV files",
            initialdir=_last_dir(),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not paths:
            if self.csv_path is None:
                self._status.set("Choose one or more Omniscan3D CSV files to begin.")
            return
        chosen = [Path(p) for p in paths]
        _remember_dir(chosen[0])
        self._begin_combine(chosen)

    def _fill_list(self, paths: list[Path]) -> None:
        self.file_list.delete(0, "end")
        for p in sort_csv_paths(paths):
            try:
                size = _fmt_bytes(p.stat().st_size)
            except OSError:
                size = "?"
            self.file_list.insert("end", f"{p.name}    {size}")

    def _begin_combine(self, paths: list[Path]) -> None:
        ordered = sort_csv_paths(paths)
        self._fill_list(ordered)
        self.csv_path = None
        self.sources = tuple(ordered)
        self._progress.set(0.0)
        n = len(ordered)
        self._status.set(
            f"Combining {n} file{'s' if n != 1 else ''}…"
            if n > 1
            else f"Preparing {ordered[0].name}…"
        )
        self._detail.set("")
        self._set_busy(True)

        def worker() -> None:
            try:
                result = combine_csvs(ordered, progress=self._on_progress)
            except CombineError as exc:
                self.root.after(0, lambda: self._combine_failed(str(exc)))
                return
            except Exception:
                msg = traceback.format_exc()
                self.root.after(0, lambda: self._combine_failed(msg))
                return
            self.root.after(0, lambda: self._combine_done(result))

        threading.Thread(target=worker, daemon=True, name="omniscan-combine").start()

    def _on_progress(self, label: str, frac: float) -> None:
        import time

        now = time.monotonic()
        if frac < 1.0 and now - self._last_progress_ui < 0.12:
            return
        self._last_progress_ui = now

        def apply() -> None:
            self._status.set(label)
            self._progress.set(float(frac))

        self.root.after(0, apply)

    def _combine_failed(self, message: str) -> None:
        self._set_busy(False)
        self._progress.set(0.0)
        self._status.set("Could not combine the selected files.")
        self._detail.set(message.splitlines()[0])
        self.messagebox.showerror(APP_NAME, message)

    def _combine_done(self, result: CombineResult) -> None:
        self.csv_path = result.out_path
        self.sources = result.sources
        self._progress.set(1.0)
        self._set_busy(False)
        if result.skipped:
            self._status.set(f"Ready: {result.out_path.name}")
            self._detail.set(f"{_fmt_bytes(result.bytes_written)}  ·  Open in Browser when you are ready.")
            return
        rows = (
            f"{result.data_lines:,} data rows, "
            if result.data_lines >= 0
            else ""
        )
        self._status.set(f"Combined {len(result.sources)} files → {result.out_path.name}")
        self._detail.set(
            f"{rows}{_fmt_bytes(result.bytes_written)}  ·  {_fmt_duration(result.elapsed)}  ·  "
            f"saved next to the first CSV. Open in Browser when you are ready."
        )

    def _launch(self) -> None:
        if self.csv_path is None:
            return
        if self.server_url:
            webbrowser.open(self.server_url)
            return
        if self._busy:
            return
        self._set_busy(True)
        self._status.set("Loading point cloud into the trimmer…")
        self._detail.set("The first load of a large CSV can take tens of seconds.")
        self.bar.configure(mode="indeterminate")
        self.bar.start(12)
        threading.Thread(target=self._serve_worker, daemon=True, name="omniscan-dash").start()

    def _serve_worker(self) -> None:
        csv_path = self.csv_path
        assert csv_path is not None
        try:
            port = _free_port(DEFAULT_PORT)
            from werkzeug.serving import make_server

            from .app import build_app

            self.root.after(0, lambda: self._status.set("Starting local web server…"))
            dash_app = build_app(csv_path)
            server = make_server("127.0.0.1", port, dash_app.server, threaded=True)
            url = f"http://127.0.0.1:{port}"
            self.server = server
            self.server_url = url
            self._serve_thread = threading.current_thread()

            def ready() -> None:
                self._busy = False
                self.bar.stop()
                self.bar.configure(mode="determinate")
                self._progress.set(1.0)
                self._status.set(f"Trimmer is running at {url}")
                self._detail.set("Close this window to stop the server.")
                self.launch_btn.configure(state="normal")
                self.choose_btn.configure(state="disabled")
                webbrowser.open(url)

            self.root.after(0, ready)
            server.serve_forever()
        except Exception:
            msg = traceback.format_exc()
            self.root.after(0, lambda: self._serve_failed(msg))

    def _serve_failed(self, message: str) -> None:
        self.server = None
        self.server_url = None
        try:
            self.bar.stop()
            self.bar.configure(mode="determinate")
        except Exception:
            pass
        self._set_busy(False)
        self._status.set("Could not start the trimmer.")
        self._detail.set(message.splitlines()[-1])
        self.messagebox.showerror(APP_NAME, message)

    def _on_close(self) -> None:
        server = self.server
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
        self.root.destroy()
        os._exit(0)

    def run(self) -> None:
        self.root.mainloop()


def main(argv: Optional[list[str]] = None) -> int:
    os.environ.setdefault("TK_SILENCE_DEPRECATION", "1")
    args = list(sys.argv if argv is None else argv)
    if any(a in ("-h", "--help") for a in args[1:]):
        print(
            f"{APP_NAME}\n\n"
            "Usage:\n"
            "  python -m scripts.desktop [file.csv ...]\n\n"
            "With no arguments, a file picker opens. Multiple CSVs are combined\n"
            "into one file next to the first selection, then Open in Browser\n"
            "starts the trimmer."
        )
        return 0

    def excepthook(exc_type, exc, tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk._default_root
            if root is None:
                dummy = tk.Tk()
                dummy.withdraw()
                messagebox.showerror(APP_NAME, msg)
                dummy.destroy()
            else:
                messagebox.showerror(APP_NAME, msg)
        except Exception:
            sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = excepthook
    app = Launcher(initial_paths=_argv_csvs(args))
    app.run()
    return 0
