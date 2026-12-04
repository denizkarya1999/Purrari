"""Inference tab (Local Inference with YOLOv26m): run the model on many photos and evaluate them.

The photos are chosen one by one, or come as a folder or a dataset's data.yaml.
Every photo is listed with what the model found in it. Where the photos have
labels, the model is also measured against them: accuracy with its interval, the
confusion matrix and the errors.
"""

from __future__ import annotations

import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from matplotlib.figure import Figure

from .. import charts, config, drawing, theme
from ..detector import emotion_scores
from ..evaluation import (
    CHOSEN,
    ROLE_INDEPENDENT,
    ROLE_TEST_SPLIT,
    ROLES,
    Dataset,
    EvaluationResult,
    ImageRecord,
    compare_summaries,
    dataset_from_photos,
    evaluate,
    load_dataset,
    load_summary,
    map_classes,
    photo_rows,
    photo_verdict,
    save_report,
    save_test_set_comparison,
    unknown_classes,
    unlabeled_images,
)
from ..theme import px
from .widgets import BarList, Card, FlowRow, ImageView, StatTile, figure_canvas, reading_text, rows_to_show, set_text

ALL_PHOTOS, ALL_ERRORS, NOT_DETECTED, NO_FACE = "All photos", "All errors", "Not detected", "Detections without a face"
# What stands under "True" for a detection that belongs to no labeled face.
WITHOUT_FACE = {"extra detection": "no face", "no label": "no label", "not counted": "not counted"}
SMALL_SET = 50  # up to this many photos are looked at one by one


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
        self.error_filter = tk.StringVar(value=ALL_PHOTOS)
        self.role = tk.StringVar(value=ROLE_TEST_SPLIT)  # what the chosen test set is to the model
        self.summaries: dict[str, dict] = {}  # role -> summary of the last run (or of a loaded report)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # --- the photos and the settings ---
        setup = Card(self, padding=12)
        setup.grid(row=0, column=0, sticky="ew")
        row = ttk.Frame(setup.body, style="Card.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Photos", style="CardHeading.TLabel").pack(side="left")
        # Packed from the right first, so a narrow window shortens the path and not the buttons.
        kind = ttk.Frame(row, style="Card.TFrame")
        kind.pack(side="right", padx=(px(16), 0))
        ttk.Label(kind, text="This is the", style="Card.TLabel").pack(side="left", padx=(0, px(6)))
        ttk.Combobox(kind, textvariable=self.role, values=[role.lower() for role in ROLES], state="readonly",
                     width=27).pack(side="left")
        self.role.set(ROLE_TEST_SPLIT.lower())
        ttk.Button(row, text="Open data.yaml…", command=self.browse_yaml).pack(side="right", padx=(px(6), 0))
        ttk.Button(row, text="Open folder…", command=self.browse_folder).pack(side="right", padx=(px(6), 0))
        ttk.Button(row, text="Choose photos…", style="Accent.TButton", command=self.choose_photos).pack(side="right")
        entry = ttk.Entry(row, textvariable=self.dataset_path)
        entry.pack(side="left", fill="x", expand=True, padx=(px(10), px(8)))
        entry.bind("<Return>", lambda _e: self.open_dataset(self.dataset_path.get()))

        row = FlowRow(setup.body, gap=16)  # wraps in a narrow window, so no button is cut off
        row.pack(fill="x", pady=(px(10), 0))
        split = ttk.Frame(row, style="Card.TFrame")
        ttk.Label(split, text="Split", style="Card.TLabel").pack(side="left")
        self.split_box = ttk.Combobox(split, textvariable=self.split, state="readonly", width=16)
        self.split_box.pack(side="left", padx=(px(6), 0))
        row.add(split)
        threshold = ttk.Frame(row, style="Card.TFrame")
        ttk.Label(threshold, text="Confidence threshold", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(threshold, textvariable=self.confidence, from_=0.05, to=0.95, increment=0.05, width=5,
                    format="%.2f").pack(side="left", padx=(px(6), 0))
        row.add(threshold)
        overlap = ttk.Frame(row, style="Card.TFrame")
        ttk.Label(overlap, text="Box overlap to match (IoU)", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(overlap, textvariable=self.match_iou, from_=0.1, to=0.9, increment=0.05, width=5,
                    format="%.2f").pack(side="left", padx=(px(6), 0))
        row.add(overlap)
        self.run_button = row.add(ttk.Button(row, text="Run evaluation", command=self.toggle_run))
        self.save_button = row.add(ttk.Button(row, text="Save report…", command=self.save, state="disabled"), gap=8)
        self.progress = row.add(ttk.Progressbar(row, mode="determinate", length=px(140)))
        self.progress_label = ttk.Label(
            setup.body, style="CardMuted.TLabel", justify="left",
            text="Choose photos, or a test set: YOLO format, or one folder per emotion. Photos with labels are "
                 "also measured against them.")
        self.progress_label.pack(anchor="w", pady=(px(8), 0))

        # --- results ---
        book = ttk.Notebook(self)
        book.grid(row=1, column=0, sticky="nsew", pady=(px(10), 0))

        # The photos come first: each one with its boxes, and next to it everything the model said about it.
        photos_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(photos_page, text="Photos")
        self.book, self.photos_page = book, photos_page
        photos_page.columnconfigure(1, weight=1)
        photos_page.rowconfigure(1, weight=1)
        filter_row = FlowRow(photos_page, gap=16)  # wraps in a narrow window, so the summary is not cut off
        filter_row.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, px(8)))
        show = ttk.Frame(filter_row, style="Card.TFrame")
        ttk.Label(show, text="Show", style="Card.TLabel").pack(side="left")
        self.filter_box = ttk.Combobox(show, textvariable=self.error_filter, state="readonly", width=24,
                                       values=[ALL_PHOTOS])
        self.filter_box.pack(side="left", padx=(px(6), 0))
        self.filter_box.bind("<<ComboboxSelected>>", lambda _e: self._fill_errors())
        filter_row.add(show)
        self.photos_summary = filter_row.add(ttk.Label(filter_row, text="", style="CardMuted.TLabel"))
        # A long file name is cut short here; the panel on the right shows it whole.
        self.error_list = ttk.Treeview(photos_page, columns=("image", "true", "predicted"), show="headings", height=8,
                                       selectmode="browse")
        for key, title, width in (("image", "Image", 170), ("true", "True", 80), ("predicted", "Model said", 140)):
            self.error_list.heading(key, text=title, anchor="w")
            self.error_list.column(key, width=px(width), minwidth=px(40), anchor="w")
        self.error_list.grid(row=1, column=0, sticky="ns")
        self.error_list.bind("<<TreeviewSelect>>", lambda _e: self._show_error())
        self.error_view = ImageView(photos_page, hint="Choose photos to see each one with the boxes of the model "
                                                      "(colored) and, where there is a label, the labeled face "
                                                      "(white).",
                                    on_resize=self._show_error)
        self.error_view.grid(row=1, column=1, sticky="nsew", padx=px(12))

        detail = ttk.Frame(photos_page, style="Card.TFrame", width=px(352))
        detail.grid(row=1, column=2, sticky="ns")
        detail.pack_propagate(False)  # a fixed side panel: its content must not stretch it
        ttk.Label(detail, text="Results for this photo", style="CardHeading.TLabel").pack(anchor="w")
        self.photo_caption = ttk.Label(detail, text="", style="CardMuted.TLabel", wraplength=px(348), justify="left")
        self.photo_caption.pack(anchor="w", pady=(px(2), 0))
        self.photo_verdict = ttk.Label(detail, text="No photo selected.", style="Card.TLabel", wraplength=px(348),
                                       justify="left")
        self.photo_verdict.pack(anchor="w", pady=(px(6), px(8)))
        self.photo_table = ttk.Treeview(detail, columns=("said", "confidence", "size", "true"), show="headings",
                                        height=3, selectmode="none")
        for key, title, width in (("said", "Model said", 98), ("confidence", "Confidence", 98),
                                  ("size", "Box size", 78), ("true", "True", 78)):
            self.photo_table.heading(key, text=title, anchor="w")
            self.photo_table.column(key, width=px(width), minwidth=px(40), anchor="w")
        self.photo_table.tag_configure("error", background=theme.HIGHLIGHT)
        self.photo_table.pack(fill="x")
        ttk.Label(detail, text="Confidence per emotion", style="CardHeading.TLabel").pack(anchor="w", pady=(px(12), 0))
        ttk.Label(detail, text="For the largest face in the photo.", style="CardMuted.TLabel").pack(
            anchor="w", pady=(0, px(6)))
        self.photo_bars = BarList(detail)
        self.photo_bars.pack(fill="x")

        # --- the numbers over all labeled faces ---
        accuracy_page = ttk.Frame(book, style="Card.TFrame", padding=px(12))
        book.add(accuracy_page, text="Accuracy")
        self.accuracy_page = accuracy_page
        flow = FlowRow(accuracy_page, gap=28)  # wraps in a narrow window, so no tile is cut off
        flow.pack(fill="x", pady=(0, px(14)))
        self.tiles = {}
        names = [("accuracy", "Overall accuracy", True), ("mean", "Average per-emotion accuracy", False),
                 ("faces", "Labeled faces", False), ("errors", "Errors", False),
                 ("baseline", "Baseline to beat", False), ("latency", "Time per image", False)]
        for key, label, hero in names:
            self.tiles[key] = flow.add(StatTile(flow, label, hero=hero))
        columns = [("emotion", "Emotion", 130), ("faces", "Faces", 80), ("correct", "Correct", 80),
                   ("accuracy", "Accuracy", 100), ("interval", "95% interval", 150),
                   ("precision", "Precision", 100), ("f1", "F1 score", 100)]
        self.table = ttk.Treeview(accuracy_page, columns=[c for c, _, _ in columns], show="headings", height=8,
                                  selectmode="none")
        for key, title, width in columns:
            anchor = "w" if key == "emotion" else "e"
            self.table.heading(key, text=title, anchor=anchor)
            self.table.column(key, width=px(width), anchor=anchor, stretch=key == "emotion")
        self.table_note = ttk.Label(
            accuracy_page, style="CardMuted.TLabel", justify="left", wraplength=px(900),
            text=("Accuracy: share of an emotion's labeled faces that were found with the right emotion (also called recall). "
                  "95% interval: Wilson score interval of that accuracy. "
                  "Precision: share of the detections given this emotion that were right. "
                  "F1 score: harmonic mean of accuracy and precision."))
        # The note is placed first, so in a low window the table gets shorter and the note stays whole.
        self.table_note.pack(side="bottom", anchor="w", pady=(px(10), 0))
        self.table.pack(fill="both", expand=True)
        accuracy_page.bind("<Configure>",
                           lambda e: self.table_note.configure(wraplength=max(px(300), e.width - px(30))), add="+")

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
        path = filedialog.askdirectory(parent=self, title="Choose a folder of photos or a dataset folder")
        if path:
            self.open_dataset(path)

    def choose_photos(self) -> None:
        patterns = " ".join(f"*{s}" for s in config.IMAGE_SUFFIXES)
        paths = filedialog.askopenfilenames(parent=self, title="Choose photos",
                                            filetypes=[("Images", patterns), ("All files", "*")])
        if paths:
            self.use_photos(list(paths))

    def use_photos(self, paths: list) -> bool:
        """Take photos chosen one by one, and run the model on them at once."""
        try:
            dataset = dataset_from_photos(paths)
        except ValueError as error:
            messagebox.showerror(config.APP_NAME, str(error))
            return False
        chosen = len(dataset.splits[CHOSEN])
        count = "1 photo" if chosen == 1 else f"{chosen:,} photos"
        self._use(dataset, f"{count} from the folder {dataset.root.name}")
        if self.app.detector is not None and not self.running:
            self.run()
        return True

    def open_dataset(self, path: str) -> bool:
        try:
            dataset = load_dataset(path)
        except (OSError, ValueError, KeyError) as error:
            messagebox.showerror(config.APP_NAME, str(error))
            return False
        self._use(dataset, str(path))
        return True

    def _use(self, dataset: Dataset, shown: str) -> None:
        self.dataset = dataset
        self.dataset_path.set(shown)
        splits = list(dataset.splits)
        self.split_box.configure(values=splits)
        self.split.set("test" if "test" in splits else splits[0])
        if dataset.chosen:
            images = dataset.splits[CHOSEN]
            labeled = len(images) - len(unlabeled_images(dataset, images))
            count = "1 photo" if len(images) == 1 else f"{len(images):,} photos"
            self.progress_label.configure(text=f"Ready. {count} chosen from {dataset.root}, {labeled} with a label.")
            return
        counts = ", ".join(f"{name}: {len(images):,} images" for name, images in dataset.splits.items())
        kind = "One folder per emotion. " if dataset.image_labels is not None else ""
        self.progress_label.configure(text=f"Ready. {kind}{counts}.")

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
                messagebox.showinfo(config.APP_NAME, "Choose photos or a test set first.")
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
        unlabeled = unlabeled_images(self.dataset, images)
        self.app.pause_camera()  # the camera would share the GPU and distort the timing

        self.running = True
        self.stop_event.clear()
        self.app.set_status(f"Running the model on {len(images):,} images ({self.split.get()})…")
        self.run_button.configure(text="Stop")
        self.save_button.configure(state="disabled")
        self.progress.configure(maximum=len(images), value=0)
        settings = {
            "role": self.current_role(),
            "dataset": str(self.dataset.root),
            "split": self.split.get(),
            "chosen_one_by_one": self.dataset.chosen,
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
                                  self.stop_event.is_set, settings, image_labels, unlabeled)
                self.app.on_ui(lambda: self._finished(result))
            except Exception as error:  # show the problem instead of failing silently
                self.app.on_ui(lambda e=error: self._failed(e))

        threading.Thread(target=work, daemon=True).start()

    def _progress(self, done: int, total: int) -> None:
        self.progress.configure(value=done)
        self.progress_label.configure(text=f"Image {done:,} of {total:,}…")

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
        without = ""
        if result.unlabeled:
            without = (" None of them has a label, so there is no accuracy: the Photos page lists what the model "
                       "found." if result.unlabeled == len(result.records)
                       else f" {result.unlabeled:,} of them have no label and count in no number.")
        self.progress_label.configure(
            text=f"Done{stopped}: {len(result.records):,} images in {result.settings['elapsed_seconds']:.1f} s."
                 + without)
        self.save_button.configure(state="normal" if result.records else "disabled")
        if result.total_faces and not self.stop_event.is_set():  # a run that was stopped early is not kept
            self.summaries[result.settings["role"]] = {**result.summary(), "from": "this session"}
        if result.total_faces:
            self.app.set_status(f"Finished: {result.overall_accuracy:.1%} of {result.total_faces:,} labeled faces "
                                "correct.")
        else:
            self.app.set_status(f"Finished: the model was run on {len(result.records):,} images without labels.")
        self._show_result()

    # ---------------------------------------------------------------- results
    def _show_result(self) -> None:
        result = self.result
        if result is None:
            return
        labeled = len(result.records) - result.unlabeled
        if result.total_faces == 0 and labeled:
            messagebox.showwarning(config.APP_NAME, "No labeled faces were found. Check that the label files are next "
                                                    "to the images (or in a labels folder).")
        rows = result.class_rows()
        overall = rows[-1]
        self.tiles["accuracy"].set(_percent(overall["accuracy"]),
                                   f"95% interval {_percent(overall['ci_low'])} to {_percent(overall['ci_high'])}"
                                   if result.total_faces else "needs photos with labels")
        self.tiles["mean"].set(_percent(result.mean_class_accuracy), "every emotion counts the same")
        self.tiles["faces"].set(f"{result.total_faces:,}", f"in {labeled:,} of {len(result.records):,} images"
                                if result.unlabeled else f"in {len(result.records):,} images")
        if result.total_faces or labeled:
            self.tiles["errors"].set(
                f"{result.total_faces - int(result.correct.sum()):,}",
                f"{result.wrong_emotion:,} wrong emotion, {result.missed:,} not detected\n"
                f"and {result.extra_detections:,} extra detections")
        else:  # no photo has a label: nothing can be called an error
            self.tiles["errors"].set("–", "needs photos with labels")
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
        self.filter_box.configure(values=[ALL_PHOTOS, ALL_ERRORS, NOT_DETECTED, NO_FACE]
                                  + [f"True emotion: {name}" for name in names])
        # A few photos are looked at one by one; a large test set is looked at through its numbers and errors.
        few = len(result.records) <= SMALL_SET or not result.total_faces
        self.error_filter.set(ALL_PHOTOS if few else ALL_ERRORS)
        self.photos_summary.configure(text=self._summary_line())
        self._fill_errors()
        one_by_one = few or result.settings.get("chosen_one_by_one")
        self.book.select(self.photos_page if one_by_one else self.accuracy_page)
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
        """List the photos: all of them, or those where something went wrong, by kind of error."""
        self.error_list.delete(*self.error_list.get_children())
        self.error_records = {}
        result = self.result
        if result is None:
            return
        names = [theme.display_name(name) for name in result.names]
        choice = self.error_filter.get()
        for record in result.records:
            if choice == ALL_PHOTOS:
                true_text, said = _photo_cells(record, names)
            else:
                wrong = [face for face in record.faces if not face.correct]
                if choice == NOT_DETECTED:
                    wrong = [face for face in wrong if face.predicted_id is None]
                elif choice.startswith("True emotion: "):
                    wrong = [face for face in wrong if names[face.true_id] == choice.split(": ", 1)[1]]
                show_extra = choice in (ALL_ERRORS, NO_FACE)
                if choice == NO_FACE:
                    wrong = []
                if not wrong and not (show_extra and record.extra):
                    continue
                true_text = ", ".join(names[face.true_id] for face in wrong) or "–"
                said = [names[f.predicted_id] if f.predicted_id is not None else "not detected" for f in wrong]
                if show_extra:
                    said += [f"extra {theme.display_name(det.label)}" for det in record.extra]
                said = ", ".join(said)
            key = str(len(self.error_records))
            self.error_records[key] = record
            self.error_list.insert("", "end", iid=key, values=(record.name, true_text, said))
        first = self.error_list.get_children()[:1]
        if first:  # show the first photo right away
            self.error_list.selection_set(first[0])
        else:
            self.error_view.clear("No photo to show here." if choice == ALL_PHOTOS else "No such errors.")
            self._show_photo_details(None)

    def _summary_line(self) -> str:
        """The run in one line, above the list of photos."""
        result = self.result
        count = len(result.records)
        parts = ["1 photo" if count == 1 else f"{count:,} photos"]
        if result.total_faces:
            parts.append(f"{int(result.correct.sum()):,} of {result.total_faces:,} labeled faces correct "
                         f"({_percent(result.overall_accuracy)})")
        if result.unlabeled:
            parts.append("without labels" if result.unlabeled == count else f"{result.unlabeled:,} without a label")
        latency = result.latency_summary()
        if latency:
            parts.append(f"{latency['median_ms']:.0f} ms per photo")
        return "  ·  ".join(parts)

    def _show_error(self) -> None:
        selection = self.error_list.selection()
        if not selection or self.result is None:
            return
        record = self.error_records.get(selection[0])
        frame = cv2.imread(str(record.path)) if record else None
        if frame is None:
            self.error_view.clear("This image could not be opened.")
            self._show_photo_details(record)
            return
        true_faces = [(self.result.names[class_id], box) for class_id, box in record.labels]
        image = drawing.render(frame, record.detections, self.error_view.target_size(), self.result.n, true_faces)
        self.error_view.show(image)
        self._show_photo_details(record, (frame.shape[1], frame.shape[0]))

    def _show_photo_details(self, record: ImageRecord | None, size: tuple[int, int] | None = None) -> None:
        """Next to the picture: every face of the photo, the confidence per emotion and the time."""
        self.photo_table.delete(*self.photo_table.get_children())
        result = self.result
        if record is None or result is None:
            self.photo_caption.configure(text="")
            self.photo_verdict.configure(text="No photo selected.")
            self.photo_bars.set_rows([])
            return
        names = [theme.display_name(name) for name in result.names]
        pixels = f"{size[0]}×{size[1]}  ·  " if size else ""
        self.photo_caption.configure(text=f"{record.name}  ·  {pixels}{record.latency_ms:.0f} ms")
        self.photo_verdict.configure(text=photo_verdict(record))
        for det, true_id, outcome in photo_rows(record):
            if det is None:
                said, confidence, box = "not detected", "–", "–"
            else:
                x1, y1, x2, y2 = det.box
                said, confidence = theme.display_name(det.label), f"{det.confidence:.1%}"
                box = f"{x2 - x1:.0f}×{y2 - y1:.0f}"
            true = names[true_id] if true_id is not None else WITHOUT_FACE[outcome]
            wrong = outcome in ("wrong emotion", "missed", "extra detection")
            self.photo_table.insert("", "end", values=(said, confidence, box, true), tags=("error",) if wrong else ())
        face = max(record.detections, key=lambda det: det.area, default=None)
        scores = emotion_scores(face, record.candidates or record.detections, result.n)
        colors = [theme.color_for(name, index, result.n) for index, name in enumerate(result.names)]
        self.photo_bars.set_rows([(names[i], float(scores[i]), colors[i], f"{scores[i]:.0%}" if face else "–")
                                  for i in rows_to_show(scores)])

    def _write_setting(self) -> None:
        """Plain-text description of how the numbers were produced, for the report."""
        set_text(self.setting_text, self.setting_description())

    def setting_description(self) -> str:
        result = self.result
        if result is None:
            return ("Nothing has been evaluated yet.\n\n"
                    "After a run this page describes the experimental setting: model, photos, thresholds, "
                    "how a face is counted as correct, the baselines and how time was measured.")
        s = result.settings
        latency = result.latency_summary()
        faces = ", ".join(f"{theme.display_name(n)} {int(c)}" for n, c in zip(result.names, result.faces))
        lines = [
            f"Model: {s.get('model')} on {s.get('device')}. {s.get('software', '')}",
            (f"Photos: {len(result.records):,} chosen one by one from {s.get('dataset')}, "
             if s.get("chosen_one_by_one") else
             f"Test set: {s.get('dataset')}, split “{s.get('split')}”, {len(result.records):,} images, ")
            + f"{result.total_faces:,} labeled faces ({faces}).",
            *([f"Without a label: {result.unlabeled:,} images. What the model found in them is listed in the "
               "Photos page and in predictions.csv; they count in no number here."] if result.unlabeled else []),
            _role_sentence(s.get("role")),
            f"Run: {s.get('evaluated_at')}, {s.get('elapsed_seconds')} s in total.",
            "",
            f"Detections: the model's boxes with confidence above {s.get('confidence_threshold'):.2f}, "
            f"image size {config.IMAGE_SIZE} px, one image at a time"
            + (", one box per face (the most confident of the boxes that overlap)." if s.get("one_box_per_face") else "."),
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
        rows = self.comparison_rows()
        if rows:  # both test sets are known: add their comparison to the report
            save_test_set_comparison(rows, self.summaries[ROLE_TEST_SPLIT], self.summaries[ROLE_INDEPENDENT],
                                     folder / "test_set_comparison.csv")
        with theme.print_colors():  # the charts of a report are light: it will be read on paper
            drawings = []
            if self.result.total_faces:  # photos without labels have nothing to chart
                drawings += [("confusion_matrix.png", lambda figure: charts.draw_confusion_matrix(figure, self.result)),
                             ("accuracy_per_emotion.png", lambda figure: charts.draw_class_accuracy(figure, self.result))]
            if rows:
                drawings.append(("test_set_comparison.png",
                                 lambda figure: charts.draw_test_sets(figure, rows, "Test split", "Independent set")))
            for name, draw in drawings:
                figure = Figure(figsize=(7, 5.4), dpi=200, layout="constrained")
                draw(figure)
                figure.savefig(folder / name)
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


def _photo_cells(record, names: list[str]) -> tuple[str, str]:
    """One photo in the list of all photos: its label, and what the model found."""
    found = ", ".join(f"{theme.display_name(det.label)} {det.confidence:.0%}"
                      for det in sorted(record.detections, key=lambda d: d.confidence, reverse=True))
    if not record.labeled:
        return "no label", found or "no face found"
    true_text = ", ".join(names[face.true_id] for face in record.faces) or "no face"
    return true_text, (found or "not detected") + ("" if record.has_error else "  ✓")


def _percent(value: float | None) -> str:
    return "–" if value is None or value != value else f"{value:.1%}"  # value != value is True only for NaN


def _number(value: float) -> str:
    return "–" if value != value else f"{value:.3f}"
