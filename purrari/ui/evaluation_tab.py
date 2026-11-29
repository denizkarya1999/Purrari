"""Evaluation tab: measure the model on a labeled test set."""

from __future__ import annotations

import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from matplotlib.figure import Figure

from .. import charts, config, drawing, theme
from ..evaluation import (
    ROLE_INDEPENDENT,
    ROLE_TEST_SPLIT,
    ROLES,
    Dataset,
    EvaluationResult,
    compare_summaries,
    evaluate,
    load_dataset,
    load_summary,
    map_classes,
    save_report,
    save_test_set_comparison,
    unknown_classes,
)
from ..theme import px
from .widgets import Card, ImageView, StatTile, figure_canvas, reading_text, set_text


class EvaluationTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=px(12))
        self.app = app
        self.dataset: Dataset | None = None
        self.result: EvaluationResult | None = None
        self.stop_event = threading.Event()
        self.running = False
        self.error_records: dict[str, object] = {}

        self.dataset_path = tk.StringVar()
        self.split = tk.StringVar()
        self.confidence = tk.DoubleVar(value=config.DEFAULT_CONFIDENCE)
        self.match_iou = tk.DoubleVar(value=config.DEFAULT_MATCH_IOU)
        self.error_filter = tk.StringVar(value="All errors")
        self.role = tk.StringVar(value=ROLE_TEST_SPLIT)  # what the chosen test set is to the model
        self.summaries: dict[str, dict] = {}  # role -> summary of the last run (or of a loaded report)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        # --- test set and settings ---
        setup = Card(self, padding=12)
        setup.grid(row=0, column=0, sticky="ew")
        row = ttk.Frame(setup.body, style="Card.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Test set", style="CardHeading.TLabel").pack(side="left")
        entry = ttk.Entry(row, textvariable=self.dataset_path)
        entry.pack(side="left", fill="x", expand=True, padx=(px(10), px(8)))
        entry.bind("<Return>", lambda _e: self.open_dataset(self.dataset_path.get()))
        ttk.Button(row, text="Open data.yaml…", command=self.browse_yaml).pack(side="left")
        ttk.Button(row, text="Open folder…", command=self.browse_folder).pack(side="left", padx=(px(6), 0))
        ttk.Label(row, text="This is the", style="Card.TLabel").pack(side="left", padx=(px(16), px(6)))
        ttk.Combobox(row, textvariable=self.role, values=[role.lower() for role in ROLES], state="readonly",
                     width=27).pack(side="left")
        self.role.set(ROLE_TEST_SPLIT.lower())

        row = ttk.Frame(setup.body, style="Card.TFrame")
        row.pack(fill="x", pady=(px(10), 0))
        ttk.Label(row, text="Split", style="Card.TLabel").pack(side="left")
        self.split_box = ttk.Combobox(row, textvariable=self.split, state="readonly", width=16)
        self.split_box.pack(side="left", padx=(px(6), px(16)))
        ttk.Label(row, text="Confidence threshold", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(row, textvariable=self.confidence, from_=0.05, to=0.95, increment=0.05, width=5, format="%.2f").pack(
            side="left", padx=(px(6), px(16)))
        ttk.Label(row, text="Box overlap to match (IoU)", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(row, textvariable=self.match_iou, from_=0.1, to=0.9, increment=0.05, width=5, format="%.2f").pack(
            side="left", padx=(px(6), px(16)))
        self.run_button = ttk.Button(row, text="Run evaluation", style="Accent.TButton", command=self.toggle_run)
        self.run_button.pack(side="left")
        self.save_button = ttk.Button(row, text="Save report…", command=self.save, state="disabled")
        self.save_button.pack(side="left", padx=(px(8), 0))
        self.progress = ttk.Progressbar(row, mode="determinate", length=px(140))
        self.progress.pack(side="left", padx=(px(16), 0))
        self.progress_label = ttk.Label(
            row, style="CardMuted.TLabel",
            text="Choose a test set: YOLO format, or one folder per emotion.")
        self.progress_label.pack(side="left", padx=(px(10), 0))

        # --- headline numbers ---
        tiles = Card(self, padding=12)
        tiles.grid(row=1, column=0, sticky="ew", pady=(px(10), 0))
        self.tiles = {}
        names = [("accuracy", "Overall accuracy", True), ("mean", "Average per-emotion accuracy", False),
                 ("faces", "Test faces", False), ("errors", "Errors", False),
                 ("baseline", "Baseline to beat", False), ("latency", "Time per image", False)]
        for column, (key, label, hero) in enumerate(names):
            tile = StatTile(tiles.body, label, hero=hero)
            tile.grid(row=0, column=column, sticky="nw", padx=(0, px(28)))
            self.tiles[key] = tile

        # --- details ---
        book = ttk.Notebook(self)
        book.grid(row=2, column=0, sticky="nsew", pady=(px(10), 0))

        charts_page = ttk.Frame(book, style="Card.TFrame", padding=px(8))
        book.add(charts_page, text="Charts")
        charts_page.columnconfigure((0, 1), weight=1, uniform="charts")
        charts_page.rowconfigure(0, weight=1)
        self.matrix_figure, self.matrix_canvas = figure_canvas(charts_page, on_hover=self._hover_matrix)
        self.matrix_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.accuracy_figure, self.accuracy_canvas = figure_canvas(charts_page)
        self.accuracy_canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")
        self.hover_label = ttk.Label(charts_page, text="", style="CardMuted.TLabel")
        self.hover_label.grid(row=1, column=0, columnspan=2, sticky="w", padx=px(6), pady=(px(2), 0))

        table_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(table_page, text="Per-emotion table")
        columns = [("emotion", "Emotion", 130), ("faces", "Faces", 80), ("correct", "Correct", 80),
                   ("accuracy", "Accuracy", 100), ("interval", "95% interval", 150),
                   ("precision", "Precision", 100), ("f1", "F1 score", 100)]
        self.table = ttk.Treeview(table_page, columns=[c for c, _, _ in columns], show="headings", height=9)
        for key, title, width in columns:
            anchor = "w" if key == "emotion" else "e"
            self.table.heading(key, text=title, anchor=anchor)
            self.table.column(key, width=px(width), anchor=anchor, stretch=key == "emotion")
        self.table.pack(fill="x")
        ttk.Label(
            table_page, style="CardMuted.TLabel", justify="left", wraplength=px(900),
            text=("Accuracy: share of an emotion's labeled faces that were found with the right emotion (also called recall). "
                  "95% interval: Wilson score interval of that accuracy. "
                  "Precision: share of the detections given this emotion that were right. "
                  "F1 score: harmonic mean of accuracy and precision."),
        ).pack(anchor="w", pady=(px(10), 0))

        errors_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(errors_page, text="Errors")
        errors_page.columnconfigure(1, weight=1)
        errors_page.rowconfigure(1, weight=1)
        filter_row = ttk.Frame(errors_page, style="Card.TFrame")
        filter_row.grid(row=0, column=0, sticky="w", pady=(0, px(8)))
        ttk.Label(filter_row, text="Show", style="Card.TLabel").pack(side="left")
        self.filter_box = ttk.Combobox(filter_row, textvariable=self.error_filter, state="readonly", width=24,
                                       values=["All errors"])
        self.filter_box.pack(side="left", padx=(px(6), 0))
        self.filter_box.bind("<<ComboboxSelected>>", lambda _e: self._fill_errors())
        self.error_list = ttk.Treeview(errors_page, columns=("true", "predicted"), show="tree headings", height=8)
        self.error_list.heading("#0", text="Image", anchor="w")
        self.error_list.heading("true", text="True", anchor="w")
        self.error_list.heading("predicted", text="Model said", anchor="w")
        self.error_list.column("#0", width=px(190))
        self.error_list.column("true", width=px(100))
        self.error_list.column("predicted", width=px(170))
        self.error_list.grid(row=1, column=0, sticky="ns")
        self.error_list.bind("<<TreeviewSelect>>", lambda _e: self._show_error())
        self.error_view = ImageView(errors_page, hint="Select an image to see the labeled face (white) "
                                                      "and what the model found (colored).", on_resize=self._show_error)
        self.error_view.grid(row=1, column=1, sticky="nsew", padx=(px(12), 0))

        # --- the test split of the training data next to an independent test set ---
        both_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(both_page, text="Both test sets")
        both_page.columnconfigure(0, weight=1, uniform="both")
        both_page.columnconfigure(1, weight=1, uniform="both")
        both_page.rowconfigure(1, weight=1)
        self.set_labels = {}
        for column, role in enumerate(ROLES):
            block = ttk.Frame(both_page, style="Card.TFrame")
            block.grid(row=0, column=column, sticky="ew", padx=(0, px(12)) if column == 0 else (px(12), 0))
            ttk.Button(block, text="Load saved report…", command=lambda r=role: self.load_report(r)).pack(side="right")
            ttk.Label(block, text=role, style="CardHeading.TLabel").pack(anchor="w")
            label = ttk.Label(block, text="Not evaluated yet.", style="CardMuted.TLabel", justify="left")
            label.pack(anchor="w")
            self.set_labels[role] = label
        self.both_figure, self.both_canvas = figure_canvas(both_page)
        self.both_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew", pady=(px(10), 0))
        side = ttk.Frame(both_page, style="Card.TFrame")
        side.grid(row=1, column=1, sticky="nsew", padx=(px(12), 0), pady=(px(10), 0))
        columns = [("emotion", "Emotion", 96), ("first", "Test split", 132), ("second", "Independent", 132),
                   ("difference", "Difference", 96), ("interval", "95% interval", 128)]
        self.both_table = ttk.Treeview(side, columns=[c for c, _, _ in columns], show="headings", height=8,
                                       selectmode="none")
        for key, title, width in columns:
            anchor = "w" if key == "emotion" else "e"
            self.both_table.heading(key, text=title, anchor=anchor)
            self.both_table.column(key, width=px(width), minwidth=px(40), anchor=anchor, stretch=key == "emotion")
        self.both_table.pack(fill="x")
        self.both_note = ttk.Label(
            side, style="CardMuted.TLabel", justify="left", wraplength=px(600),
            text="Difference: accuracy on the independent set minus accuracy on the test split, in percentage "
                 "points, with a 95% interval (Newcombe's method). An interval that does not include 0 means the "
                 "two accuracies really differ. Faces per set are in brackets.")
        self.both_note.pack(anchor="w", pady=(px(8), 0))
        side.bind("<Configure>", lambda e: self.both_note.configure(wraplength=max(px(200), e.width - px(8))))

        setting_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(setting_page, text="Experimental setting")
        self.setting_text = reading_text(setting_page)
        self._write_setting()
        self._draw_charts()
        self._show_both()

    # ---------------------------------------------------------------- dataset
    def browse_yaml(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Choose the dataset's data.yaml",
                                          filetypes=[("YAML file", "*.yaml *.yml"), ("All files", "*")])
        if path:
            self.open_dataset(path)

    def browse_folder(self) -> None:
        path = filedialog.askdirectory(parent=self, title="Choose the dataset folder")
        if path:
            self.open_dataset(path)

    def open_dataset(self, path: str) -> bool:
        try:
            self.dataset = load_dataset(path)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror(config.APP_NAME, str(error))
            return False
        self.dataset_path.set(str(path))
        splits = list(self.dataset.splits)
        self.split_box.configure(values=splits)
        self.split.set("test" if "test" in splits else splits[0])
        counts = ", ".join(f"{name}: {len(images):,} images" for name, images in self.dataset.splits.items())
        kind = "One folder per emotion. " if self.dataset.image_labels is not None else ""
        self.progress_label.configure(text=f"Ready. {kind}{counts}.")
        return True

    def current_role(self) -> str:
        return next(role for role in ROLES if role.lower() == self.role.get())

    # -------------------------------------------------------------------- run
    def toggle_run(self) -> None:
        if self.running:
            self.stop_event.set()
            self.progress_label.configure(text="Stopping…")
        else:
            self.run()

    def run(self) -> None:
        detector = self.app.detector
        if detector is None:
            messagebox.showinfo(config.APP_NAME, "Load a model first.")
            return
        if self.dataset is None and not (self.dataset_path.get() and self.open_dataset(self.dataset_path.get())):
            if not self.dataset_path.get():
                messagebox.showinfo(config.APP_NAME, "Choose a test set first.")
            return
        try:
            # Classes the model does not know (for example "contempt") are left out and named in the report.
            class_map = map_classes(self.dataset.names, detector.names, skip_unknown=True)
            confidence, match_iou = float(self.confidence.get()), float(self.match_iou.get())
        except (ValueError, tk.TclError) as error:
            messagebox.showerror(config.APP_NAME, str(error))
            return
        skipped = unknown_classes(self.dataset.names, detector.names)
        images = self.dataset.splits[self.split.get()]
        image_labels = self.dataset.image_labels
        self.app.pause_camera()  # the camera would share the GPU and distort the timing

        self.running = True
        self.stop_event.clear()
        self.app.set_status(f"Evaluating {len(images):,} images of the “{self.split.get()}” split…")
        self.run_button.configure(text="Stop")
        self.save_button.configure(state="disabled")
        self.progress.configure(maximum=len(images), value=0)
        settings = {
            "role": self.current_role(),
            "dataset": str(self.dataset.root),
            "split": self.split.get(),
            "skipped_classes": skipped,
            "device": self.app.device_name,
            "software": self.app.versions,
        }

        def progress(done: int, total: int) -> None:
            if done % 5 == 0 or done == total:
                self.app.on_ui(lambda: self._progress(done, total))

        def work():
            try:
                result = evaluate(detector, images, class_map, confidence, match_iou, progress,
                                  self.stop_event.is_set, settings, image_labels)
                self.app.on_ui(lambda: self._finished(result))
            except Exception as error:  # show the problem instead of failing silently
                self.app.on_ui(lambda e=error: self._failed(e))

        threading.Thread(target=work, daemon=True).start()

    def _progress(self, done: int, total: int) -> None:
        self.progress.configure(value=done)
        self.progress_label.configure(text=f"Evaluating image {done:,} of {total:,}…")

    def _failed(self, error: Exception) -> None:
        self.running = False
        self.run_button.configure(text="Run evaluation")
        self.progress_label.configure(text="Evaluation failed.")
        messagebox.showerror(config.APP_NAME, f"{type(error).__name__}: {error}")

    def _finished(self, result: EvaluationResult) -> None:
        self.running = False
        self.run_button.configure(text="Run evaluation")
        self.result = result
        stopped = " (stopped early)" if self.stop_event.is_set() else ""
        self.progress_label.configure(
            text=f"Done{stopped}: {len(result.records):,} images in {result.settings['elapsed_seconds']:.1f} s.")
        self.save_button.configure(state="normal" if result.total_faces else "disabled")
        if result.total_faces and not self.stop_event.is_set():  # a run that was stopped early is not kept
            self.summaries[result.settings["role"]] = {**result.summary(), "from": "this session"}
        self.app.set_status(f"Evaluation finished: {result.overall_accuracy:.1%} of {result.total_faces:,} faces correct."
                            if result.total_faces else "Evaluation finished: no labeled faces found.")
        self._show_result()

    # ---------------------------------------------------------------- results
    def _show_result(self) -> None:
        result = self.result
        if result is None:
            return
        if result.total_faces == 0:
            messagebox.showwarning(config.APP_NAME, "No labeled faces were found. Check that the label files are next "
                                                    "to the images (or in a labels folder).")
        rows = result.class_rows()
        overall = rows[-1]
        self.tiles["accuracy"].set(_percent(overall["accuracy"]),
                                   f"95% interval {_percent(overall['ci_low'])} to {_percent(overall['ci_high'])}")
        self.tiles["mean"].set(_percent(result.mean_class_accuracy), "every emotion counts the same")
        self.tiles["faces"].set(f"{result.total_faces:,}", f"in {len(result.records):,} images")
        self.tiles["errors"].set(
            f"{result.total_faces - int(result.correct.sum()):,}",
            f"{result.wrong_emotion:,} wrong emotion, {result.missed:,} not detected\n"
            f"and {result.extra_detections:,} extra detections")
        self.tiles["baseline"].set(_percent(result.majority_baseline),
                                   f"always the most common emotion\n(random guess: {_percent(result.chance_baseline)})")
        latency = result.latency_summary()
        if latency:
            self.tiles["latency"].set(f"{latency['median_ms']:.0f} ms",
                                      f"95% under {latency['p95_ms']:.0f} ms\n{latency['images_per_second']:.1f} images per second")

        self.table.delete(*self.table.get_children())
        for row in rows:
            self.table.insert("", "end", values=(
                theme.display_name(row["emotion"]), f"{row['faces']:,}", f"{row['correct']:,}", _percent(row["accuracy"]),
                f"{_percent(row['ci_low'])} to {_percent(row['ci_high'])}", _percent(row["precision"]),
                _number(row["f1"])))

        names = [theme.display_name(name) for name in result.names]
        self.filter_box.configure(values=["All errors", "Not detected", "Detections without a face"]
                                  + [f"True emotion: {name}" for name in names])
        self.error_filter.set("All errors")
        self._fill_errors()
        self._write_setting()
        self._draw_charts()
        self._show_both()

    # ----------------------------------------------------------- both test sets
    def load_report(self, role: str) -> None:
        """Use a report saved earlier for one of the two test sets, instead of running it again."""
        start = config.OUTPUTS_DIR if config.OUTPUTS_DIR.is_dir() else config.ROOT
        path = filedialog.askopenfilename(parent=self, title=f"Choose the summary.json of the report: {role.lower()}",
                                          initialdir=start, filetypes=[("Report summary", "summary.json *.json")])
        if path:
            self.use_report(role, path)

    def use_report(self, role: str, path: str) -> bool:
        try:
            summary = load_summary(path)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror(config.APP_NAME, f"Could not read this report.\n\n{error}")
            return False
        saved_as = summary.get("role")
        if saved_as in ROLES and saved_as != role and not messagebox.askyesno(
                config.APP_NAME, f"This report was saved as “{saved_as.lower()}”.\n\nUse it as the "
                                 f"{role.lower()} anyway?", parent=self):
            return False
        self.summaries[role] = {**summary, "from": f"saved report {Path(path).resolve().parent.name}"}
        self._show_both()
        return True

    def comparison_rows(self) -> list[dict]:
        if all(role in self.summaries for role in ROLES):
            return compare_summaries(self.summaries[ROLE_TEST_SPLIT], self.summaries[ROLE_INDEPENDENT])
        return []

    def _show_both(self) -> None:
        for role in ROLES:
            summary = self.summaries.get(role)
            if summary is None:
                self.set_labels[role].configure(text="Not evaluated yet.")
                continue
            self.set_labels[role].configure(
                text=f"{Path(str(summary.get('dataset', ''))).name}, split “{summary.get('split', '')}”: "
                     f"{_percent(summary['overall_accuracy'])} of {summary['faces']:,} faces\n"
                     f"Model {summary.get('model', '?')}, from {summary.get('from', 'a report')}")
        rows = self.comparison_rows()
        self.both_table.delete(*self.both_table.get_children())
        for row in rows:
            self.both_table.insert("", "end", values=(
                theme.display_name(row["emotion"]),
                f"{_percent(row['first_accuracy'])}  ({row['first_faces']:,})",
                f"{_percent(row['second_accuracy'])}  ({row['second_faces']:,})",
                "–" if row["difference"] != row["difference"] else f"{row['difference'] * 100:+.1f} points",
                "–" if row["difference"] != row["difference"]
                else f"{row['difference_low'] * 100:+.1f} to {row['difference_high'] * 100:+.1f}"))
        charts.draw_test_sets(self.both_figure, rows, "Test split", "Independent set")
        self.both_canvas.draw_idle()

    def _draw_charts(self) -> None:
        charts.draw_confusion_matrix(self.matrix_figure, self.result)
        charts.draw_class_accuracy(self.accuracy_figure, self.result)
        self.matrix_canvas.draw_idle()
        self.accuracy_canvas.draw_idle()

    def _hover_matrix(self, event) -> None:
        text = ""
        if self.result is not None and event.inaxes is not None and event.xdata is not None and self.matrix_figure.axes:
            if event.inaxes is self.matrix_figure.axes[0]:
                text = charts.confusion_cell_text(self.result, event.xdata, event.ydata)
        self.hover_label.configure(text=text)

    def _fill_errors(self) -> None:
        """List the images where something went wrong, filtered by kind of error."""
        self.error_list.delete(*self.error_list.get_children())
        self.error_records = {}
        result = self.result
        if result is None:
            return
        names = [theme.display_name(name) for name in result.names]
        choice = self.error_filter.get()
        for record in result.records:
            if not record.has_error:
                continue
            wrong = [face for face in record.faces if not face.correct]
            if choice == "Not detected":
                wrong = [face for face in wrong if face.predicted_id is None]
            elif choice.startswith("True emotion: "):
                wrong = [face for face in wrong if names[face.true_id] == choice.split(": ", 1)[1]]
            show_extra = choice in ("All errors", "Detections without a face")
            if choice == "Detections without a face":
                wrong = []
            if not wrong and not (show_extra and record.extra):
                continue
            true_text = ", ".join(names[face.true_id] for face in wrong) or "–"
            said = [names[f.predicted_id] if f.predicted_id is not None else "not detected" for f in wrong]
            if show_extra:
                said += [f"extra {theme.display_name(det.label)}" for det in record.extra]
            key = str(len(self.error_records))
            self.error_records[key] = record
            self.error_list.insert("", "end", iid=key, text=record.name, values=(true_text, ", ".join(said)))

    def _show_error(self) -> None:
        selection = self.error_list.selection()
        if not selection or self.result is None:
            return
        record = self.error_records.get(selection[0])
        frame = cv2.imread(str(record.path)) if record else None
        if frame is None:
            self.error_view.clear("This image could not be opened.")
            return
        true_faces = [(self.result.names[class_id], box) for class_id, box in record.labels]
        image = drawing.render(frame, record.detections, self.error_view.target_size(), self.result.n, true_faces)
        self.error_view.show(image)

    def _write_setting(self) -> None:
        """Plain-text description of how the numbers were produced, for the report."""
        set_text(self.setting_text, self.setting_description())

    def setting_description(self) -> str:
        result = self.result
        if result is None:
            return ("Nothing has been evaluated yet.\n\n"
                    "After a run this page describes the experimental setting: model, test set, thresholds, "
                    "how a face is counted as correct, the baselines and how time was measured.")
        s = result.settings
        latency = result.latency_summary()
        faces = ", ".join(f"{theme.display_name(n)} {int(c)}" for n, c in zip(result.names, result.faces))
        lines = [
            f"Model: {s.get('model')} on {s.get('device')}. {s.get('software', '')}",
            f"Test set: {s.get('dataset')}, split “{s.get('split')}”, {len(result.records):,} images, "
            f"{result.total_faces:,} labeled faces ({faces}).",
            _role_sentence(s.get("role")),
            f"Run: {s.get('evaluated_at')}, {s.get('elapsed_seconds')} s in total.",
            "",
            f"Detections: the model's boxes with confidence above {s.get('confidence_threshold'):.2f}, "
            f"image size {config.IMAGE_SIZE} px, one image at a time.",
        ]
        if str(s.get("labels", "")).startswith("one emotion"):
            lines += [
                "Labels: one emotion per image, taken from the name of its folder. The images have no labeled boxes, "
                "so the whole image counts as the face.",
                "Matching: the detection with the highest confidence gives the predicted emotion. Further detections "
                "in the same image cannot be judged without a box and are not counted.",
                "Correct: that detection has the right emotion. An image without any detection and an image with the "
                "wrong emotion are both errors.",
            ]
        else:
            lines += [
                f"Matching: a detection belongs to a labeled face when their boxes overlap with IoU above "
                f"{s.get('match_iou'):.2f}. Each detection keeps the face it overlaps most and each face keeps its "
                "best detection, so one face gets at most one detection (the rule of the Ultralytics confusion "
                "matrix).",
                "Correct: the face has a matching detection with the right emotion. A face without a detection and a "
                "face with the wrong emotion are both errors.",
            ]
        if s.get("skipped_classes"):
            lines.append(f"Left out: images of classes the model does not have ({', '.join(s['skipped_classes'])}).")
        lines += [
            "",
            "Overall accuracy: correct faces divided by all labeled faces.",
            "Average per-emotion accuracy: the accuracy of each emotion, averaged, so every emotion counts the same.",
            "95% interval: Wilson score interval. It shows how far the accuracy could move with another test sample "
            "of the same size.",
            f"Baselines: always answering the most common emotion gives {_percent(result.majority_baseline)}; "
            f"guessing one of the {result.n} emotions at random gives {_percent(result.chance_baseline)}.",
        ]
        if latency:
            lines += [
                "",
                f"Time per image: wall-clock time of one model call (preprocessing, inference, postprocessing), after "
                f"one warm-up call. Median {latency['median_ms']:.1f} ms, mean {latency['mean_ms']:.1f} ms, "
                f"95th percentile {latency['p95_ms']:.1f} ms. Reading the image from disk is not included.",
            ]
        return "\n".join(lines)

    # ----------------------------------------------------------------- saving
    def save(self) -> None:
        if self.result is None:
            return
        config.OUTPUTS_DIR.mkdir(exist_ok=True)
        parent = filedialog.askdirectory(parent=self, title="Choose where to save the report folder",
                                         initialdir=config.OUTPUTS_DIR)
        if not parent:
            return
        folder = save_report(self.result, Path(parent) / f"evaluation_{datetime.now():%Y%m%d_%H%M%S}")
        (folder / "experimental_setting.txt").write_text(self.setting_description() + "\n")
        for name, draw in (("confusion_matrix.png", charts.draw_confusion_matrix),
                           ("accuracy_per_emotion.png", charts.draw_class_accuracy)):
            figure = Figure(figsize=(7, 5.4), dpi=200, layout="constrained")
            draw(figure, self.result)
            figure.savefig(folder / name)
        rows = self.comparison_rows()
        if rows:  # both test sets are known: add their comparison to the report
            save_test_set_comparison(rows, self.summaries[ROLE_TEST_SPLIT], self.summaries[ROLE_INDEPENDENT],
                                     folder / "test_set_comparison.csv")
            figure = Figure(figsize=(7, 5.4), dpi=200, layout="constrained")
            charts.draw_test_sets(figure, rows, "Test split", "Independent set")
            figure.savefig(folder / "test_set_comparison.png")
        self.app.set_status(f"Report saved to {folder}")

    def refresh_model(self) -> None:
        """A new model was loaded: the old numbers no longer describe it."""
        self.stop_event.set()

    def shutdown(self) -> None:
        self.stop_event.set()


def _role_sentence(role: str | None) -> str:
    if role == ROLE_INDEPENDENT:
        return ("Role: independent test set, as chosen in the window. That means a dataset that was not used to "
                "train or tune the model.")
    return ("Role: test split of the training data, as chosen in the window. The images come from the same "
            "collection as the training images but were held out from training.")


def _percent(value: float | None) -> str:
    return "–" if value is None or value != value else f"{value:.1%}"  # value != value is True only for NaN


def _number(value: float) -> str:
    return "–" if value != value else f"{value:.3f}"
