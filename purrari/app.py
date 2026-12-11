"""The main window: header with the model, the tabs and a status bar."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import config, theme
from .planner import PlannerSettings
from .theme import px
from .detector import EmotionDetector, device_label, find_default_weights


class PurrariApp(tk.Tk):
    def __init__(self, weights: str | Path | None = None, camera: int | str | None = None):
        super().__init__(className="Purrari")
        self.title(config.APP_NAME)
        # Roomy on a large screen, but never larger than the screen itself.
        theme.setup_tk(self)
        theme.setup_matplotlib()
        width = min(px(1500), self.winfo_screenwidth() - px(80))
        height = min(px(960), self.winfo_screenheight() - px(120))
        self.geometry(f"{width}x{height}")
        # Tall enough for the side panel of the Coach tab, which is the tallest thing in the window.
        self.minsize(min(px(1100), width), min(px(950), height))

        self.detector: EmotionDetector | None = None
        self.device_name = ""
        self.versions = ""
        self.camera_source = camera
        self.confidence = tk.DoubleVar(value=config.DEFAULT_CONFIDENCE)  # shared by the Live and Files tabs
        self.one_box = tk.BooleanVar(value=True)
        self.device_choice = tk.StringVar(value="Automatic")
        self._ui_tasks: queue.Queue = queue.Queue()  # work that background threads hand to the main thread
        self._loading = False
        self.planner_settings, self._planner_settings_problem = self._load_planner_settings()
        self.log_folder: Path | None = None  # where the last session log was saved

        self._set_icon()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(30, self._run_ui_tasks)
        self.after(150, lambda: self.load_model(weights or find_default_weights()))

    # ------------------------------------------------------------------ layout
    def _set_icon(self) -> None:
        icon = config.ASSETS_DIR / "icon-256.png"
        if icon.is_file():
            from PIL import Image, ImageTk

            picture = Image.open(icon)
            self._icon = ImageTk.PhotoImage(picture)
            self.iconphoto(True, self._icon)
            size = px(36)  # the small copy shown in the header
            self._small_icon = ImageTk.PhotoImage(picture.resize((size, size), Image.LANCZOS))

    def _build(self) -> None:
        # Imported here so the window classes can refer back to this module.
        from .ui.about_tab import AboutTab
        from .ui.coach_tab import CoachTab
        from .ui.compare_tab import CompareTab
        from .ui.evaluation_tab import EvaluationTab
        from .ui.files_tab import FilesTab
        from .ui.live_tab import LiveTab

        header = ttk.Frame(self, style="Header.TFrame", padding=(px(16), px(10)))
        header.pack(fill="x")
        if hasattr(self, "_small_icon"):
            ttk.Label(header, image=self._small_icon, style="Header.TLabel").pack(side="left", padx=(0, px(10)))
        titles = ttk.Frame(header, style="Header.TFrame")
        titles.pack(side="left")
        ttk.Label(titles, text="Purrari", style="Title.TLabel").pack(anchor="w")
        ttk.Label(titles, text="Face-Based Emotion Detection", style="HeaderMuted.TLabel").pack(anchor="w")

        ttk.Button(header, text="Load model…", command=self.choose_model).pack(side="right")
        device = ttk.Combobox(header, textvariable=self.device_choice, values=["Automatic", "CPU only"],
                              state="readonly", width=11)
        device.pack(side="right", padx=(0, px(8)))
        device.bind("<<ComboboxSelected>>", lambda _e: self.reload_model())
        ttk.Label(header, text="Device", style="HeaderMuted.TLabel").pack(side="right", padx=(px(16), px(6)))
        model = ttk.Frame(header, style="Header.TFrame")
        model.pack(side="right")
        self.model_label = ttk.Label(model, text="No model loaded", style="HeaderHeading.TLabel")
        self.model_label.pack(anchor="e")
        self.model_note = ttk.Label(model, text="", style="HeaderMuted.TLabel")
        self.model_note.pack(anchor="e")
        tk.Frame(self, background=theme.BORDER, height=1).pack(fill="x")

        self.banner = ttk.Label(self, text="", style="Warning.TLabel")  # shown only when something needs attention

        self.status = ttk.Label(self, text="", style="Muted.TLabel", padding=(px(16), px(6)))
        self.status.pack(side="bottom", fill="x")

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, pady=(px(6), 0))
        self.coach = CoachTab(self.tabs, self)
        self.compare = CompareTab(self.tabs, self)
        self.live = LiveTab(self.tabs, self)
        self.files = FilesTab(self.tabs, self)
        self.evaluation = EvaluationTab(self.tabs, self)
        self.about = AboutTab(self.tabs, self)
        # The coach and its comparison come first: they are what the project is about.
        self.tabs.add(self.coach, text="Coach")
        self.tabs.add(self.compare, text="Action comparison")
        self.tabs.add(self.live, text="Live YOLOv26m Inference")
        self.tabs.add(self.files, text="Local File Inference with Actions")
        self.tabs.add(self.evaluation, text="Local Inference with YOLOv26m")
        self.tabs.add(self.about, text="About")
        self.tabs.select(self.coach)  # the window opens on the Coach
        self.pages = [self.coach, self.compare, self.live, self.files, self.evaluation, self.about]
        if self._planner_settings_problem:  # a setting that is silently ignored would change results unnoticed
            self.after(600, lambda: messagebox.showwarning(config.APP_NAME, self._planner_settings_problem))

    # ------------------------------------------------- threads and status bar
    def on_ui(self, task) -> None:
        """Ask the main thread to run `task`. Safe to call from any thread."""
        self._ui_tasks.put(task)

    def _run_ui_tasks(self) -> None:
        try:
            while True:
                self._ui_tasks.get_nowait()()
        except queue.Empty:
            pass
        self.after(30, self._run_ui_tasks)

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def show_banner(self, text: str) -> None:
        if text:
            self.banner.configure(text=text)
            self.banner.pack(fill="x", before=self.tabs)
        else:
            self.banner.pack_forget()

    def pause_camera(self, keep=None) -> None:
        """Stop the camera in every tab except `keep`: there is one camera and one GPU."""
        for page in (self.live, self.coach):
            if page is not keep and page.running:
                page.stop()

    # ---------------------------------------------------------------- planner
    @staticmethod
    def _load_planner_settings() -> tuple[PlannerSettings, str]:
        """The defaults, or the user's own from planner_settings.json. Returns (settings, problem)."""
        path = config.PLANNER_SETTINGS_FILE
        if not path.is_file():
            return PlannerSettings(), ""
        try:
            return PlannerSettings.load(path), ""
        except (OSError, ValueError, TypeError) as error:
            return PlannerSettings(), (f"Could not read {path.name}:\n{error}\n\nThe default planner settings "
                                       "are used instead.")

    def set_planner_settings(self, settings: PlannerSettings) -> None:
        self.planner_settings = settings
        self.coach.planner_settings_changed()
        self.files.planner_settings_changed()
        self.set_status("Planner settings applied.")

    # ------------------------------------------------------------------ model
    def choose_model(self) -> None:
        patterns = " ".join(f"*{s}" for s in config.WEIGHT_SUFFIXES)
        start = config.MODELS_DIR if config.MODELS_DIR.is_dir() else config.ROOT
        path = filedialog.askopenfilename(parent=self, title="Choose model weights", initialdir=start,
                                          filetypes=[("Model weights", patterns), ("All files", "*")])
        if path:
            self.load_model(path)

    def reload_model(self) -> None:
        if self.detector is not None:
            self.load_model(self.detector.path)

    def load_model(self, path: str | Path | None) -> None:
        """Load the weights in a background thread so the window stays responsive."""
        if path is None:
            self.show_banner(f"No model found. Put the trained weights (for example yolo26m_emotion_best.pt) in "
                             f"{config.MODELS_DIR} or choose a file with “Load model…”.")
            self.set_status("No model loaded.")
            return
        if self._loading:
            return
        self._loading = True
        self.pause_camera()
        self.set_status(f"Loading {Path(path).name}…")
        self.model_label.configure(text="Loading…")
        self.model_note.configure(text=Path(path).name)
        wanted = "cpu" if self.device_choice.get() == "CPU only" else "auto"

        def work():
            try:
                import torch
                import ultralytics

                detector = EmotionDetector(path, wanted, notify=lambda text: self.on_ui(lambda: self.set_status(text)))
                detector.warm_up()
                device = device_label(detector.device)
                versions = f"Ultralytics {ultralytics.__version__}, PyTorch {torch.__version__.split('+')[0]}."
                if detector.runtime == "ONNX Runtime":  # say what really ran the model, also in saved reports
                    import onnxruntime

                    versions = f"{versions[:-1]}, model run with ONNX Runtime {onnxruntime.__version__}."
                self.on_ui(lambda: self._model_loaded(detector, device, versions))
            except Exception as error:  # a wrong or damaged file must not close the window
                self.on_ui(lambda e=error: self._model_failed(path, e))

        threading.Thread(target=work, daemon=True).start()

    def _model_loaded(self, detector: EmotionDetector, device: str, versions: str) -> None:
        self._loading = False
        self.detector = detector
        self.device_name, self.versions = device, versions
        names = [theme.display_name(detector.names[i]) for i in sorted(detector.names)]
        kind = "emotions" if theme.is_emotion_model(detector.names) else "classes"
        self.model_label.configure(text=detector.path.name)
        runtime = "" if detector.runtime == "PyTorch" else f"  ·  {detector.runtime}"
        self.model_note.configure(text=f"{len(names)} {kind}  ·  {device}{runtime}")
        if theme.is_emotion_model(detector.names):
            self.show_banner("")
        else:
            listed = ", ".join(names[:6]) + ("…" if len(names) > 6 else "")
            self.show_banner(f"This model does not detect emotions (its classes: {listed}). "
                             "Load the YOLO26m emotion weights to see emotion results.")
        self.set_status(f"Model ready: {detector.path.name} on {device}. {versions} {detector.runtime_note}".strip())
        for page in self.pages:
            page.refresh_model()

    def _model_failed(self, path, error: Exception) -> None:
        self._loading = False
        if self.detector is None:
            self.model_label.configure(text="No model loaded")
            self.model_note.configure(text="")
        else:
            self.model_label.configure(text=self.detector.path.name)
            self.model_note.configure(text=f"{self.detector.n_classes} classes  ·  {self.device_name}")
        self.set_status(f"Could not load {Path(path).name}.")
        messagebox.showerror(config.APP_NAME, f"Could not load {Path(path).name}.\n\n{type(error).__name__}: {error}")

    def close(self) -> None:
        for page in self.pages:
            page.shutdown()
        self.destroy()

