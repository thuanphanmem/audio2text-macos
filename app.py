from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time
from tkinter import filedialog, messagebox
import tkinter as tk
from tkinter import scrolledtext, ttk


ROOT_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = ROOT_DIR / "settings.json"
DEFAULT_MLX_PYTHON = Path(os.environ.get("MLX_WHISPER_PYTHON", shutil.which("python3") or "python3"))
DEFAULT_CACHE_DIR = Path(os.environ.get("MLX_WHISPER_CACHE_DIR", str(ROOT_DIR / ".cache" / "hf")))
HELPER_SCRIPT = ROOT_DIR / "transcribe_chunk.py"
MODEL_ALIASES = {
    "mlx-community/whisper-large-v3": "mlx-community/whisper-large-v3-mlx",
}
MODEL_OPTIONS = [
    "mlx-community/whisper-large-v3-mlx",
    "mlx-community/whisper-large-v3-turbo",
]
CHUNK_OPTIONS = ["180", "300", "600", "900"]

PALETTE = {
    "bg": "#f6f1e8",
    "card": "#fffaf2",
    "soft": "#efe6d6",
    "accent": "#0f766e",
    "accent_dark": "#115e59",
    "text": "#1f2937",
    "muted": "#6b7280",
    "border": "#d6c9b6",
    "warning": "#b45309",
    "danger": "#b91c1c",
    "success": "#166534",
}


@dataclass
class FileJob:
    path: str
    duration: float
    status: str = "Chờ"
    progress: float = 0.0
    output_path: str = ""

    @property
    def name(self) -> str:
        return Path(self.path).name


def format_seconds(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_percent(value: float) -> str:
    return f"{value:0.0f}%"


class TranscriberApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MLX Whisper Studio")
        self.root.geometry("1320x860")
        self.root.minsize(1180, 760)
        self.root.configure(bg=PALETTE["bg"])

        self.log_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.current_process: subprocess.Popen[str] | None = None
        self.session_log_path: Path | None = None
        self.active_model_path: str = ""

        self.jobs: list[FileJob] = []
        self.tree_nodes: dict[str, str] = {}
        self.total_duration = 0.0

        self.python_var = tk.StringVar()
        self.cache_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.model_var = tk.StringVar()
        self.chunk_var = tk.StringVar()

        self.app_status_var = tk.StringVar(value="Sẵn sàng")
        self.current_file_var = tk.StringVar(value="Chưa có tác vụ")
        self.current_output_var = tk.StringVar(value="Chưa tạo file output")
        self.current_progress_label_var = tk.StringVar(value="0 / 0")
        self.overall_progress_label_var = tk.StringVar(value="0%")

        self.summary_files_var = tk.StringVar(value="0 file")
        self.summary_duration_var = tk.StringVar(value="00:00")
        self.summary_done_var = tk.StringVar(value="0 xong")
        self.summary_model_var = tk.StringVar(value=MODEL_OPTIONS[0].split("/")[-1])

        self.show_advanced_var = tk.BooleanVar(value=False)

        self._load_settings()
        self._configure_style()
        self._build_ui()
        self._refresh_summary()

        self.root.after(150, self._drain_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_settings(self) -> None:
        defaults = {
            "python_path": str(DEFAULT_MLX_PYTHON),
            "cache_dir": str(DEFAULT_CACHE_DIR),
            "output_dir": str(ROOT_DIR / "outputs"),
            "model": MODEL_OPTIONS[0],
            "chunk_seconds": "300",
            "show_advanced": False,
        }

        data = defaults.copy()
        if SETTINGS_FILE.exists():
            try:
                loaded = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data.update({k: v for k, v in loaded.items() if v not in (None, "")})
            except Exception:
                pass

        data["model"] = MODEL_ALIASES.get(str(data["model"]), str(data["model"]))

        self.python_var.set(str(data["python_path"]))
        self.cache_var.set(str(data["cache_dir"]))
        self.output_var.set(str(data["output_dir"]))
        self.model_var.set(str(data["model"]))
        self.chunk_var.set(str(data["chunk_seconds"]))
        self.show_advanced_var.set(bool(data["show_advanced"]))

    def _save_settings(self) -> None:
        payload = {
            "python_path": self.python_var.get(),
            "cache_dir": self.cache_var.get(),
            "output_dir": self.output_var.get(),
            "model": self.model_var.get(),
            "chunk_seconds": self.chunk_var.get(),
            "show_advanced": self.show_advanced_var.get(),
        }
        SETTINGS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _configure_style(self) -> None:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure(".", background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("App.TFrame", background=PALETTE["bg"])
        style.configure("Card.TFrame", background=PALETTE["card"], relief="flat")
        style.configure("Panel.TLabelframe", background=PALETTE["card"], bordercolor=PALETTE["border"])
        style.configure("Panel.TLabelframe.Label", background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure("Muted.TLabel", background=PALETTE["bg"], foreground=PALETTE["muted"])
        style.configure("CardTitle.TLabel", background=PALETTE["card"], foreground=PALETTE["muted"], font=("SF Pro Text", 11))
        style.configure("CardValue.TLabel", background=PALETTE["card"], foreground=PALETTE["text"], font=("SF Pro Display", 18, "bold"))
        style.configure("Hero.TLabel", background=PALETTE["bg"], foreground=PALETTE["text"], font=("SF Pro Display", 24, "bold"))
        style.configure("SubHero.TLabel", background=PALETTE["bg"], foreground=PALETTE["muted"], font=("SF Pro Text", 11))
        style.configure("Accent.TButton", background=PALETTE["accent"], foreground="#ffffff", borderwidth=0, padding=(14, 10))
        style.map("Accent.TButton", background=[("active", PALETTE["accent_dark"]), ("disabled", PALETTE["soft"])])
        style.configure("Ghost.TButton", background=PALETTE["card"], foreground=PALETTE["text"], bordercolor=PALETTE["border"], padding=(12, 9))
        style.map("Ghost.TButton", background=[("active", PALETTE["soft"])])
        style.configure("TEntry", fieldbackground="#fffefb", bordercolor=PALETTE["border"])
        style.configure("TCombobox", fieldbackground="#fffefb", bordercolor=PALETTE["border"])
        style.configure(
            "Treeview",
            background="#fffefb",
            fieldbackground="#fffefb",
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            rowheight=34,
        )
        style.configure("Treeview.Heading", background=PALETTE["soft"], foreground=PALETTE["text"], relief="flat")
        style.map("Treeview", background=[("selected", "#d8f0eb")], foreground=[("selected", PALETTE["text"])])
        style.configure("TNotebook", background=PALETTE["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 8), background=PALETTE["soft"])
        style.map("TNotebook.Tab", background=[("selected", PALETTE["card"])])
        style.configure("Horizontal.TProgressbar", troughcolor=PALETTE["soft"], background=PALETTE["accent"], bordercolor=PALETTE["soft"])

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, style="App.TFrame", padding=18)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=0)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(2, weight=1)

        self._build_header(container)
        self._build_sidebar(container)
        self._build_main(container)

    def _build_header(self, parent: ttk.Frame) -> None:
        header = ttk.Frame(parent, style="App.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.columnconfigure(0, weight=1)

        title_block = ttk.Frame(header, style="App.TFrame")
        title_block.grid(row=0, column=0, sticky="w")
        ttk.Label(title_block, text="MLX Whisper Studio", style="Hero.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            title_block,
            text="Chọn file, chạy theo lô, xem tiến trình và transcript đổ dần.",
            style="SubHero.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

        action_row = ttk.Frame(header, style="App.TFrame")
        action_row.grid(row=0, column=1, sticky="e")
        ttk.Button(action_row, text="Chọn file", style="Ghost.TButton", command=self._choose_files).pack(side="left", padx=(0, 8))
        ttk.Button(action_row, text="Mở output", style="Ghost.TButton", command=self._open_output_dir).pack(side="left", padx=(0, 8))
        ttk.Button(action_row, text="Chạy", style="Accent.TButton", command=self._start).pack(side="left", padx=(0, 8))
        ttk.Button(action_row, text="Dừng", style="Ghost.TButton", command=self._stop).pack(side="left")

    def _build_sidebar(self, parent: ttk.Frame) -> None:
        sidebar = ttk.Frame(parent, style="App.TFrame")
        sidebar.grid(row=1, column=0, rowspan=2, sticky="nsw", pady=(18, 0), padx=(0, 18))
        sidebar.columnconfigure(0, weight=1)

        cards = ttk.Frame(sidebar, style="App.TFrame")
        cards.grid(row=0, column=0, sticky="ew")
        cards.columnconfigure((0, 1), weight=1)

        self._build_metric_card(cards, 0, 0, "Tệp đã chọn", self.summary_files_var)
        self._build_metric_card(cards, 0, 1, "Tổng thời lượng", self.summary_duration_var)
        self._build_metric_card(cards, 1, 0, "Đã hoàn tất", self.summary_done_var)
        self._build_metric_card(cards, 1, 1, "Model", self.summary_model_var)

        settings_panel = ttk.LabelFrame(sidebar, text="Thiết lập", style="Panel.TLabelframe", padding=14)
        settings_panel.grid(row=1, column=0, sticky="ew", pady=(18, 0))
        settings_panel.columnconfigure(1, weight=1)

        self._add_entry_row(settings_panel, 0, "Thư mục output", self.output_var, self._choose_output)

        tk.Label(settings_panel, text="Model", bg=PALETTE["card"], fg=PALETTE["text"]).grid(row=1, column=0, sticky="w", pady=8)
        model_box = ttk.Combobox(settings_panel, textvariable=self.model_var, values=MODEL_OPTIONS, state="readonly")
        model_box.grid(row=1, column=1, sticky="ew", pady=8)
        model_box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_summary())

        tk.Label(settings_panel, text="Chunk giây", bg=PALETTE["card"], fg=PALETTE["text"]).grid(row=2, column=0, sticky="w", pady=8)
        chunk_box = ttk.Combobox(settings_panel, textvariable=self.chunk_var, values=CHUNK_OPTIONS, state="readonly")
        chunk_box.grid(row=2, column=1, sticky="ew", pady=8)

        ttk.Checkbutton(
            settings_panel,
            text="Hiện cấu hình nâng cao",
            variable=self.show_advanced_var,
            command=self._toggle_advanced,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.advanced_frame = ttk.Frame(settings_panel, style="Card.TFrame")
        self.advanced_frame.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.advanced_frame.columnconfigure(1, weight=1)
        self._add_entry_row(self.advanced_frame, 0, "Python MLX", self.python_var, self._choose_python, bg=PALETTE["card"])
        self._add_entry_row(self.advanced_frame, 1, "Cache model", self.cache_var, self._choose_cache, bg=PALETTE["card"])
        self._toggle_advanced()

        queue_actions = ttk.Frame(sidebar, style="App.TFrame")
        queue_actions.grid(row=2, column=0, sticky="ew", pady=(18, 0))
        ttk.Button(queue_actions, text="Xóa file chọn", style="Ghost.TButton", command=self._remove_selected_files).pack(fill="x")
        ttk.Button(queue_actions, text="Xóa toàn bộ", style="Ghost.TButton", command=self._clear_files).pack(fill="x", pady=(10, 0))

    def _build_metric_card(self, parent: ttk.Frame, row: int, col: int, title: str, variable: tk.StringVar) -> None:
        card = ttk.Frame(parent, style="Card.TFrame", padding=14)
        card.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0), pady=(0 if row == 0 else 8, 0))
        ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(card, textvariable=variable, style="CardValue.TLabel").pack(anchor="w", pady=(6, 0))

    def _build_main(self, parent: ttk.Frame) -> None:
        main = ttk.Frame(parent, style="App.TFrame")
        main.grid(row=1, column=1, rowspan=2, sticky="nsew", pady=(18, 0))
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)

        progress_panel = ttk.LabelFrame(main, text="Trạng thái chạy", style="Panel.TLabelframe", padding=14)
        progress_panel.grid(row=0, column=0, sticky="ew")
        progress_panel.columnconfigure(0, weight=1)

        tk.Label(progress_panel, textvariable=self.app_status_var, bg=PALETTE["card"], fg=PALETTE["text"], font=("SF Pro Text", 12, "bold")).grid(row=0, column=0, sticky="w")
        tk.Label(progress_panel, textvariable=self.current_file_var, bg=PALETTE["card"], fg=PALETTE["muted"]).grid(row=1, column=0, sticky="w", pady=(4, 0))

        self.overall_bar = ttk.Progressbar(progress_panel, mode="determinate")
        self.overall_bar.grid(row=2, column=0, sticky="ew", pady=(12, 4))
        tk.Label(progress_panel, textvariable=self.overall_progress_label_var, bg=PALETTE["card"], fg=PALETTE["muted"]).grid(row=3, column=0, sticky="w")

        self.file_bar = ttk.Progressbar(progress_panel, mode="determinate")
        self.file_bar.grid(row=4, column=0, sticky="ew", pady=(12, 4))
        tk.Label(progress_panel, textvariable=self.current_progress_label_var, bg=PALETTE["card"], fg=PALETTE["muted"]).grid(row=5, column=0, sticky="w")

        tk.Label(progress_panel, text="Output hiện tại", bg=PALETTE["card"], fg=PALETTE["muted"]).grid(row=6, column=0, sticky="w", pady=(12, 2))
        tk.Label(progress_panel, textvariable=self.current_output_var, bg=PALETTE["card"], fg=PALETTE["text"]).grid(row=7, column=0, sticky="w")

        queue_panel = ttk.LabelFrame(main, text="Hàng đợi", style="Panel.TLabelframe", padding=14)
        queue_panel.grid(row=1, column=0, sticky="nsew", pady=(16, 0))
        queue_panel.columnconfigure(0, weight=1)
        queue_panel.rowconfigure(0, weight=1)

        self.queue_tree = ttk.Treeview(
            queue_panel,
            columns=("duration", "status", "progress"),
            show="headings",
            selectmode="extended",
            height=8,
        )
        self.queue_tree.heading("duration", text="Thời lượng")
        self.queue_tree.heading("status", text="Trạng thái")
        self.queue_tree.heading("progress", text="Tiến độ")
        self.queue_tree.column("duration", width=120, anchor="center")
        self.queue_tree.column("status", width=140, anchor="center")
        self.queue_tree.column("progress", width=120, anchor="center")
        self.queue_tree["displaycolumns"] = ("duration", "status", "progress")
        self.queue_tree.grid(row=0, column=0, sticky="nsew")
        self.queue_tree.bind("<Double-1>", self._open_selected_output)
        queue_scroll = ttk.Scrollbar(queue_panel, orient="vertical", command=self.queue_tree.yview)
        queue_scroll.grid(row=0, column=1, sticky="ns")
        self.queue_tree.configure(yscrollcommand=queue_scroll.set)

        # Separate visible name column using tree text keeps it cleaner.
        self.queue_tree["show"] = "tree headings"
        self.queue_tree.heading("#0", text="Tên file")
        self.queue_tree.column("#0", width=430, anchor="w")

        bottom = ttk.Notebook(main)
        bottom.grid(row=2, column=0, sticky="nsew", pady=(16, 0))

        transcript_tab = ttk.Frame(bottom, style="Card.TFrame", padding=12)
        transcript_tab.columnconfigure(0, weight=1)
        transcript_tab.rowconfigure(0, weight=1)
        self.transcript_text = scrolledtext.ScrolledText(
            transcript_tab,
            wrap="word",
            font=("SF Mono", 12),
            background="#fffefb",
            foreground=PALETTE["text"],
            relief="flat",
            padx=12,
            pady=12,
        )
        self.transcript_text.grid(row=0, column=0, sticky="nsew")

        log_tab = ttk.Frame(bottom, style="Card.TFrame", padding=12)
        log_tab.columnconfigure(0, weight=1)
        log_tab.rowconfigure(0, weight=1)
        self.log_text = scrolledtext.ScrolledText(
            log_tab,
            wrap="word",
            font=("SF Mono", 11),
            background="#fffefb",
            foreground=PALETTE["text"],
            relief="flat",
            padx=12,
            pady=12,
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")

        bottom.add(transcript_tab, text="Transcript")
        bottom.add(log_tab, text="Nhật ký")

    def _add_entry_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        browse,
        bg: str | None = None,
    ) -> None:
        background = bg or PALETTE["card"]
        tk.Label(parent, text=label, bg=background, fg=PALETTE["text"]).grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=8, padx=(0, 8))
        ttk.Button(parent, text="Chọn", style="Ghost.TButton", command=browse).grid(row=row, column=2, pady=8)

    def _toggle_advanced(self) -> None:
        if self.show_advanced_var.get():
            self.advanced_frame.grid()
        else:
            self.advanced_frame.grid_remove()

    def _choose_python(self) -> None:
        path = filedialog.askopenfilename(title="Chọn Python MLX")
        if path:
            self.python_var.set(path)

    def _choose_cache(self) -> None:
        path = filedialog.askdirectory(title="Chọn thư mục cache model")
        if path:
            self.cache_var.set(path)

    def _choose_output(self) -> None:
        path = filedialog.askdirectory(title="Chọn thư mục output")
        if path:
            self.output_var.set(path)

    def _choose_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Chọn file âm thanh",
            filetypes=[("Audio", "*.m4a *.mp3 *.wav *.aac *.flac"), ("All files", "*.*")],
        )
        if not paths:
            return

        added = 0
        for path in paths:
            if any(job.path == path for job in self.jobs):
                continue
            try:
                duration = self._probe_duration(Path(path))
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Không đọc được file", f"{path}\n\n{exc}")
                continue
            self.jobs.append(FileJob(path=path, duration=duration))
            added += 1

        if added:
            self._refresh_queue_tree()
            self._refresh_summary()
            self._set_status("Đã thêm file vào hàng đợi")

    def _remove_selected_files(self) -> None:
        selected = set(self.queue_tree.selection())
        if not selected:
            return
        self.jobs = [job for job in self.jobs if self.tree_nodes.get(job.path) not in selected]
        self._refresh_queue_tree()
        self._refresh_summary()

    def _clear_files(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showwarning("Đang chạy", "Hãy dừng tác vụ trước khi xóa toàn bộ.")
            return
        self.jobs.clear()
        self._refresh_queue_tree()
        self._refresh_summary()
        self.transcript_text.delete("1.0", tk.END)
        self.log_text.delete("1.0", tk.END)
        self.current_file_var.set("Chưa có tác vụ")
        self.current_output_var.set("Chưa tạo file output")
        self.current_progress_label_var.set("0 / 0")
        self.overall_progress_label_var.set("0%")
        self.overall_bar.configure(value=0, maximum=100)
        self.file_bar.configure(value=0, maximum=100)

    def _refresh_queue_tree(self) -> None:
        self.queue_tree.delete(*self.queue_tree.get_children())
        self.tree_nodes.clear()
        for job in self.jobs:
            node = self.queue_tree.insert(
                "",
                "end",
                text=job.name,
                values=(format_seconds(job.duration), job.status, format_percent(job.progress)),
            )
            self.tree_nodes[job.path] = node

    def _refresh_summary(self) -> None:
        self.total_duration = sum(job.duration for job in self.jobs)
        completed = sum(1 for job in self.jobs if job.status == "Xong")
        self.summary_files_var.set(f"{len(self.jobs)} file")
        self.summary_duration_var.set(format_seconds(self.total_duration))
        self.summary_done_var.set(f"{completed} xong")
        self.summary_model_var.set(self.model_var.get().split("/")[-1])

    def _validate(self) -> bool:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showwarning("Đang chạy", "Tiến trình hiện tại chưa xong.")
            return False
        if not self.jobs:
            messagebox.showwarning("Thiếu file", "Hãy chọn ít nhất một file âm thanh.")
            return False
        if not Path(self.python_var.get()).exists():
            messagebox.showerror("Sai cấu hình", "Không tìm thấy Python MLX.")
            return False
        if not HELPER_SCRIPT.exists():
            messagebox.showerror("Sai cấu hình", "Không tìm thấy helper transcribe_chunk.py.")
            return False
        try:
            chunk_seconds = int(self.chunk_var.get())
            if chunk_seconds <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Sai cấu hình", "Chunk giây phải là số nguyên dương.")
            return False
        return True

    def _start(self) -> None:
        if not self._validate():
            return

        self._save_settings()
        self.stop_event.clear()
        self.transcript_text.delete("1.0", tk.END)
        self.log_text.delete("1.0", tk.END)
        self.current_output_var.set("Chưa tạo file output")
        self.overall_bar.configure(value=0, maximum=100)
        self.file_bar.configure(value=0, maximum=100)
        self.current_progress_label_var.set("Chuẩn bị xử lý")
        self.overall_progress_label_var.set("0%")

        for job in self.jobs:
            job.status = "Chờ"
            job.progress = 0.0
            job.output_path = ""

        self._refresh_queue_tree()
        self._refresh_summary()
        self._set_status("Đang chạy")
        output_dir = Path(self.output_var.get())
        output_dir.mkdir(parents=True, exist_ok=True)
        self.session_log_path = output_dir / f"transcribe-session-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
        self.session_log_path.write_text("", encoding="utf-8")

        self.worker_thread = threading.Thread(target=self._run_pipeline, daemon=True)
        self.worker_thread.start()

    def _stop(self) -> None:
        self.stop_event.set()
        if self.current_process and self.current_process.poll() is None:
            self.current_process.terminate()
        self._log("Đã gửi yêu cầu dừng.")

    def _run_pipeline(self) -> None:
        total_duration = sum(job.duration for job in self.jobs) or 1.0
        completed_duration = 0.0

        try:
            output_dir = Path(self.output_var.get())
            output_dir.mkdir(parents=True, exist_ok=True)
            resolved_model = MODEL_ALIASES.get(self.model_var.get(), self.model_var.get())
            self._queue_status("Chuẩn bị model")
            self._queue_current_file(f"Nạp model: {resolved_model}")
            self._queue_file_progress(2, "Đang kiểm tra snapshot local của model")
            self._log(f"Kiểm tra model: {resolved_model}")
            self.active_model_path = self._resolve_local_model_path(resolved_model)
            self._log(f"Model local: {self.active_model_path}")
            self._queue_file_progress(6, "Model đã sẵn sàng")

            for index, job in enumerate(self.jobs, start=1):
                if self.stop_event.is_set():
                    job.status = "Đã dừng"
                    self._queue_job_refresh(job)
                    break

                audio_path = Path(job.path)
                job.status = "Đang chạy"
                job.progress = 0.0
                self._queue_job_refresh(job)
                self._queue_status(f"Đang xử lý: {job.name}")
                self._queue_current_file(f"{job.name} | File {index}/{len(self.jobs)}")
                self._log(f"Bắt đầu file: {audio_path}")

                chunk_seconds = int(self.chunk_var.get())
                timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                work_dir = Path(tempfile.mkdtemp(prefix="mlx-whisper-gui-"))
                chunk_dir = work_dir / "chunks"
                chunk_dir.mkdir(parents=True, exist_ok=True)

                try:
                    self._split_audio(audio_path, chunk_dir, chunk_seconds)
                    chunk_files = sorted(chunk_dir.glob("chunk_*.m4a"))
                    if not chunk_files:
                        raise RuntimeError("Không tách được chunk nào.")

                    transcript_path = output_dir / f"{audio_path.stem}-{timestamp}.txt"
                    transcript_path.write_text("", encoding="utf-8")
                    job.output_path = str(transcript_path)
                    self._queue_current_output(job.output_path)
                    self._queue_transcript("", reset=True)
                    self._queue_job_refresh(job)
                    self._log(f"Output: {transcript_path}")

                    total_chunks = len(chunk_files)
                    processed_seconds = 0.0

                    for chunk_index, chunk_path in enumerate(chunk_files, start=1):
                        if self.stop_event.is_set():
                            job.status = "Đã dừng"
                            self._queue_job_refresh(job)
                            break

                        chunk_output = work_dir / f"{chunk_path.stem}.txt"
                        self._transcribe_chunk(chunk_path, chunk_output)
                        chunk_text = chunk_output.read_text(encoding="utf-8").strip()

                        if chunk_text:
                            with transcript_path.open("a", encoding="utf-8") as handle:
                                handle.write(chunk_text + "\n\n")
                            self._queue_transcript(chunk_text + "\n\n")

                        processed_seconds = min(job.duration, chunk_index * chunk_seconds)
                        job.progress = (chunk_index / total_chunks) * 100
                        self._queue_job_refresh(job)
                        self._queue_file_progress(
                            job.progress,
                            f"{format_seconds(processed_seconds)} / {format_seconds(job.duration)} | Chunk {chunk_index}/{total_chunks}",
                        )

                        overall = ((completed_duration + processed_seconds) / total_duration) * 100
                        self._queue_overall_progress(overall)
                        self._log(f"Xong chunk {chunk_index}/{total_chunks}: {chunk_path.name}")

                    if not self.stop_event.is_set():
                        job.status = "Xong"
                        job.progress = 100.0
                        completed_duration += job.duration
                        self._queue_job_refresh(job)
                        self._queue_overall_progress((completed_duration / total_duration) * 100)
                        self._log(f"Xong file: {job.name}")
                finally:
                    shutil.rmtree(work_dir, ignore_errors=True)

            if self.stop_event.is_set():
                self._queue_status("Đã dừng")
            else:
                self._queue_status("Hoàn tất")
        except Exception as exc:  # noqa: BLE001
            self.log_queue.put(("error", str(exc)))
            self._queue_status("Lỗi")
        finally:
            self.current_process = None
            self._refresh_summary_async()

    def _probe_duration(self, audio_path: Path) -> float:
        command = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nk=1:nw=1",
            str(audio_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())

    def _split_audio(self, audio_path: Path, chunk_dir: Path, chunk_seconds: int) -> None:
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-f",
            "segment",
            "-segment_time",
            str(chunk_seconds),
            "-c",
            "copy",
            str(chunk_dir / "chunk_%03d.m4a"),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg split lỗi:\n{result.stderr}")

    def _transcribe_chunk(self, chunk_path: Path, chunk_output: Path) -> None:
        env = os.environ.copy()
        env["HF_HOME"] = self.cache_var.get()
        env["HF_HUB_DISABLE_XET"] = "1"
        resolved_model = self.active_model_path or MODEL_ALIASES.get(self.model_var.get(), self.model_var.get())
        command = [
            self.python_var.get(),
            str(HELPER_SCRIPT),
            str(chunk_path),
            "--model",
            resolved_model,
            "--output",
            str(chunk_output),
        ]
        self.current_process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        started_at = time.time()
        last_heartbeat = started_at

        while True:
            if self.current_process.poll() is not None:
                break

            if time.time() - last_heartbeat >= 15:
                elapsed = time.time() - started_at
                self._log(
                    f"Chunk đang chạy {chunk_path.name} | {elapsed:.0f}s | model local đã nạp: {bool(self.active_model_path)}"
                )
                last_heartbeat = time.time()

            if self.stop_event.is_set():
                self.current_process.terminate()
                break

            time.sleep(0.2)

        remaining_stdout, remaining_stderr = self.current_process.communicate()
        stdout = remaining_stdout or ""
        stderr = remaining_stderr or ""
        if stdout.strip():
            self._log(f"[chunk stdout]\n{stdout.strip()}")
        if stderr.strip():
            self._log(f"[chunk stderr]\n{stderr.strip()}")
        if self.current_process.returncode != 0:
            raise RuntimeError(
                "Transcribe chunk lỗi:\n"
                f"Chunk: {chunk_path}\n"
                f"STDOUT:\n{stdout}\n"
                f"STDERR:\n{stderr}"
            )

    def _resolve_local_model_path(self, resolved_model: str) -> str:
        env = os.environ.copy()
        env["HF_HOME"] = self.cache_var.get()
        env["HF_HUB_DISABLE_XET"] = "1"
        command = [
            self.python_var.get(),
            "-c",
            (
                "from huggingface_hub import snapshot_download; "
                f"print(snapshot_download(repo_id={resolved_model!r}))"
            ),
        ]
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            raise RuntimeError(
                "Không resolve được model local.\n"
                f"Model: {resolved_model}\n"
                f"STDOUT:\n{result.stdout}\n"
                f"STDERR:\n{result.stderr}"
            )
        snapshot_path = result.stdout.strip().splitlines()[-1].strip()
        if not snapshot_path:
            raise RuntimeError(f"Không lấy được đường dẫn snapshot cho model {resolved_model}.")
        return snapshot_path

    def _open_output_dir(self) -> None:
        output_dir = Path(self.output_var.get())
        output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["open", str(output_dir)], check=False)

    def _open_selected_output(self, _event=None) -> None:
        selection = self.queue_tree.selection()
        if not selection:
            return
        item_id = selection[0]
        job = next((job for job in self.jobs if self.tree_nodes.get(job.path) == item_id), None)
        if job and job.output_path and Path(job.output_path).exists():
            subprocess.run(["open", job.output_path], check=False)

    def _set_status(self, text: str) -> None:
        self.app_status_var.set(text)

    def _queue_status(self, message: str) -> None:
        self.log_queue.put(("status", message))

    def _queue_current_file(self, message: str) -> None:
        self.log_queue.put(("current_file", message))

    def _queue_current_output(self, message: str) -> None:
        self.log_queue.put(("current_output", message))

    def _queue_file_progress(self, value: float, label: str) -> None:
        self.log_queue.put(("file_progress", (value, label)))

    def _queue_overall_progress(self, value: float) -> None:
        self.log_queue.put(("overall_progress", value))

    def _queue_transcript(self, text: str, reset: bool = False) -> None:
        self.log_queue.put(("transcript", (text, reset)))

    def _queue_job_refresh(self, job: FileJob) -> None:
        self.log_queue.put(("job_refresh", (job.path, job.status, job.progress)))

    def _refresh_summary_async(self) -> None:
        self.log_queue.put(("summary", None))

    def _log(self, message: str) -> None:
        timestamped = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        if self.session_log_path:
            try:
                with self.session_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(timestamped + "\n")
            except Exception:
                pass
        self.log_queue.put(("log", timestamped))

    def _drain_queue(self) -> None:
        try:
            while True:
                event, payload = self.log_queue.get_nowait()
                if event == "status":
                    self._set_status(str(payload))
                elif event == "current_file":
                    self.current_file_var.set(str(payload))
                elif event == "current_output":
                    self.current_output_var.set(str(payload))
                elif event == "file_progress":
                    value, label = payload  # type: ignore[misc]
                    self.file_bar.configure(value=value)
                    self.current_progress_label_var.set(str(label))
                elif event == "overall_progress":
                    value = float(payload)
                    self.overall_bar.configure(value=value)
                    self.overall_progress_label_var.set(format_percent(value))
                elif event == "transcript":
                    text, reset = payload  # type: ignore[misc]
                    if reset:
                        self.transcript_text.delete("1.0", tk.END)
                    if text:
                        self.transcript_text.insert(tk.END, text)
                        self.transcript_text.see(tk.END)
                elif event == "log":
                    self.log_text.insert(tk.END, str(payload) + "\n")
                    self.log_text.see(tk.END)
                elif event == "job_refresh":
                    path, status, progress = payload  # type: ignore[misc]
                    for job in self.jobs:
                        if job.path == path:
                            job.status = str(status)
                            job.progress = float(progress)
                            break
                    self._refresh_queue_tree()
                    self._refresh_summary()
                elif event == "summary":
                    self._refresh_summary()
                elif event == "error":
                    self._set_status("Lỗi")
                    self.log_text.insert(tk.END, f"LỖI: {payload}\n")
                    self.log_text.see(tk.END)
                    messagebox.showerror("Lỗi", str(payload))
        except queue.Empty:
            pass
        finally:
            self.root.after(150, self._drain_queue)

    def _on_close(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            if not messagebox.askyesno("Đang chạy", "Tiến trình đang chạy. Bạn vẫn muốn đóng app?"):
                return
            self._stop()
        self._save_settings()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    TranscriberApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
