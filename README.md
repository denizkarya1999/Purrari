<img src="assets/icon-64.png" alt="Purrari icon" width="64" height="64">

# Purrari Face-Based Emotion Detection

A desktop application that shows and measures what a **YOLO26m face-emotion detector** does: live on a webcam, on your own images and videos, and on a labeled test set. Built with Python, Tkinter and [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/).

The model finds each face and names one of seven emotions: **Happy, Neutral, Sad, Surprise, Anger, Disgust, Fear**. Purrari is the results-and-evaluation tool of a course project: its job is to make the model's behavior visible and to produce the tables and figures a results section needs.

By [denizkarya1999](https://github.com/denizkarya1999) · [personal website](https://denizkarya1999.github.io/)

## What it does

| Tab | What you see |
|---|---|
| **Live camera** | Real-time detection on a webcam. The current emotion, the confidence for each of the seven emotions, a 30-second timeline, and session numbers: frames per second, camera-to-screen delay, model time. |
| **Files** | Detection on images, folders of images and videos you choose. A table of the faces in each image, a summary over all files, a per-frame timeline for videos, CSV export and annotated images. |
| **Evaluation** | Accuracy on a labeled test set: overall and per emotion with 95% confidence intervals, a confusion matrix, baselines, time per image, a browsable list of every error, and a written description of the experimental setting. |
| **Training results** | The model's training setup and its loss and validation curves, read from the weights file itself. |

Two ideas from the project proposal are built into the Live tab:

- **Averaging over time.** One frame can flip between emotions. Purrari averages the scores of the main face over a window you choose (0 to 3 seconds) and shows both labels, the per-frame one and the averaged one, with a count of how often each one changed.
- **End-to-end delay.** "Camera to screen" is measured from the moment a frame is grabbed to the moment its result is drawn, so it includes everything, not only the model.

## Install

Purrari needs Python 3.10 or later. On Ubuntu or Debian, Tkinter comes as a system package:

```bash
sudo apt install python3-tk python3-venv
```

Then, in the project folder:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

`pip` installs PyTorch together with Ultralytics. An NVIDIA GPU is used when PyTorch can see one; otherwise the model runs on the CPU. You can force the CPU with the **Device** box in the window.

## Add the model

The trained weights are on Hugging Face: [Purrari - Facial Emotion Recognition Model](https://huggingface.co/denizkaryaacikbas/Purrari-Facial-Emotion-Recognition-Model). Download `yolo26m_emotion_best.pt` from the model page into the `models/` folder, or use the Hugging Face command line (`pip install huggingface_hub`):

```bash
hf download denizkaryaacikbas/Purrari-Facial-Emotion-Recognition-Model yolo26m_emotion_best.pt --local-dir models
```

Purrari loads the weights it finds in `models/` at start. You can also pick any file with **Load model…**.

Purrari accepts Ultralytics `.pt` weights and TorchScript exports. ONNX files can be chosen too, but that path is untested. If you load a model that is not an emotion model, the window says so and still shows that model's own classes.

> **Only load weights you trust.** A `.pt` file is a Python pickle and can run code when it is opened.

## Run

```bash
./Run_Purrari.sh
```

or

```bash
.venv/bin/python main.py --weights models/yolo26m_emotion_best.pt --camera 0
```

`--camera` takes a camera number, a video file or a stream address. Both options can be left out.

The window follows the desktop's display scale (it reads `Xft.dpi` on X11 and XWayland). If it comes out too small or too large, set the scale yourself, for example `PURRARI_SCALE=2 ./Run_Purrari.sh`.

## Evaluate on a test set

1. Export the dataset in **YOLO format**: images with one `.txt` label file each, and a `data.yaml` that lists the class names. The model in this project was trained on [Emotion recognition, version 3](https://universe.roboflow.com/alaa-haitham/emotion-recognition-rjl9w-ykhyk/dataset/3) from Roboflow Universe.
2. Open the **Evaluation** tab, choose the `data.yaml` (or a folder of images), pick the split (`test`) and press **Run evaluation**.
3. **Save report…** writes everything to one folder (see [Saved files](#saved-files)).

Class names are matched by name, not by number, so a dataset that lists the emotions in another order, or spells them `angry` or `surprised`, still lines up with the model.

### How the numbers are computed

- **Detections.** The model's boxes with confidence above the threshold (default 0.25), at image size 640, one image at a time.
- **Matching.** A detection belongs to a labeled face when their boxes overlap with IoU above the threshold (default 0.45). Each detection keeps the face it overlaps most and each face keeps its best detection, so one face gets at most one detection. This is the rule of the Ultralytics confusion matrix; a unit test checks that Purrari produces the identical matrix.
- **Correct.** The face has a matching detection with the right emotion. A face that was not detected and a face with the wrong emotion are both errors.
- **Overall accuracy.** Correct faces divided by all labeled faces.
- **Average per-emotion accuracy.** The accuracy of each emotion, averaged, so every emotion counts the same however many faces it has.
- **95% interval.** The Wilson score interval. It shows how far an accuracy could move with another test sample of the same size. An emotion with few test faces gets a wide interval.
- **Baselines.** Always answering the most common emotion, and guessing one of the emotions at random. The accuracy chart draws the first one as a dashed line.
- **Precision and F1** per emotion, in the table: of all detections given an emotion, the share that was right.
- **Time per image.** Wall-clock time of one model call (preprocessing, inference, postprocessing) after one warm-up call: median, mean and 95th percentile. Reading the image from disk is not included.

The defaults (confidence 0.25, IoU 0.45) are the ones Ultralytics uses for the confusion matrix in `model.val()`, so the matrix can be compared with the one from the training notebook. Both can be changed before a run, for example to IoU 0.5.

## Saved files

Everything is saved only when you ask for it, by default under `outputs/`.

| From | File | Content |
|---|---|---|
| Evaluation | `summary.json` | Settings, accuracies with intervals, error counts, baselines, timing |
| | `per_emotion.csv` | Faces, correct, accuracy, interval, precision and F1 per emotion |
| | `confusion_matrix.csv` | Counts, rows = predicted, columns = true |
| | `predictions.csv` | One row per labeled face and per extra detection |
| | `confusion_matrix.png`, `accuracy_per_emotion.png` | The two charts at print resolution |
| | `experimental_setting.txt` | The description shown in the window |
| Files | CSV of all faces, annotated images | |
| Live camera | Snapshot, session log (one row per frame) | |
| Training results | Training curves as PNG | |

## Project layout

```text
main.py                  Start the application
purrari/
├── app.py               Main window, model loading, tabs
├── detector.py          Ultralytics wrapper: detections, per-emotion scores
├── evaluation.py        Test-set loading, matching, metrics, report files
├── smoothing.py         Averaging over time, label-change counter
├── training_log.py      Training history from the weights file or results.csv
├── charts.py            Confusion matrix, accuracy chart, training curves
├── drawing.py           Boxes and labels on a frame
├── video.py             Camera and video thread
├── theme.py             Colors, fonts, display scale
└── ui/                  One file per tab, plus shared widgets
tests/                   Unit tests
tools/make_icon.py       Draws the application icon
```

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .
```

The tests cover box matching (including equality with the Ultralytics confusion matrix on random data), the metrics, the Wilson interval, dataset and label reading, class-name mapping, averaging over time and the training-history reader.

## Limits

- **Close-up faces.** The emotion model was trained on portraits in which the face fills most of the picture. In a quick check it found a frontal face that filled about 40% or more of the picture's height and missed it at 30% or less. Sit close to the camera, and expect "no face" on wide photos.
- The emotion colors are told apart by their labels as well as by color; some pairs are close for color-blind viewers, so every colored mark has its name next to it.
- "Confidence per emotion" shows, for the main face, the highest confidence the model gave to each emotion among its overlapping boxes. These are detector confidences, not probabilities that add up to 100%.
- A model with more than 12 classes gets tables but no confusion-matrix chart.
- Tested on Ubuntu with X11 and XWayland. Nothing is Linux-only by design, but Windows and macOS are untested.

## AI use

The application code in this repository was written with Claude Code (Anthropic) under the author's direction. The application does not generate or change results: every number it shows is computed at run time from the model's own outputs and the labels you give it.

## Credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), used for the model and for inference.
- [Emotion recognition dataset](https://universe.roboflow.com/alaa-haitham/emotion-recognition-rjl9w-ykhyk) on Roboflow Universe, used to train and test the model.
