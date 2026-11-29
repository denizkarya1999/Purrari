<img src="assets/icon-64.png" alt="Purrari icon" width="64" height="64">

# Purrari Face-Based Emotion Detection

A desktop application that shows and measures what a **YOLO26m face-emotion detector** does: live on a webcam, on your own images and videos, and on a labeled test set. On top of the detector it runs a small **interaction coach** that turns the emotion it sees into one recommended action, planned with uniform-cost search and compared with an if-then baseline. Built with Python, Tkinter and [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/).

The model finds each face and names one of seven emotions: **Happy, Neutral, Sad, Surprise, Anger, Disgust, Fear**. Purrari is the results-and-evaluation tool of a course project: its job is to make the behavior of the model and of the coach visible, and to produce the tables and figures a results section needs.

By [denizkarya1999](https://github.com/denizkarya1999) · [personal website](https://denizkarya1999.github.io/)

## What it does

| Tab | What you see |
|---|---|
| **Coach** | The webcam prototype of the interaction coach: the recommended action on screen, the plan and its cost, the interaction state, and **Continue** and **Stop** buttons for what the person says. A switch chooses the agent that decides, uniform-cost search or the if-then rules, and the other one is shown next to it. |
| **Action comparison** | Both agents on the same scripted scenarios: how often each one matches the reference actions, where they differ, and the action-comparison report. |
| **Live camera** | Real-time detection on a webcam. The current emotion, the confidence for each of the seven emotions, a 30-second timeline, and session numbers: frames per second, camera-to-screen delay, model time. |
| **Files** | Detection on images, folders of images and videos you choose. A table of the faces in each image, a summary over all files, a per-frame timeline for videos, CSV export and annotated images. |
| **Evaluation** | Accuracy on a labeled test set: overall and per emotion with 95% confidence intervals, a confusion matrix, baselines, time per image, a browsable list of every error, and a written description of the experimental setting. |
| **Training results** | The model's training setup and its loss and validation curves, read from the weights file itself. |

The window opens on the **Coach** tab.

Three ideas from the project proposal are built into the live tabs:

- **Averaging over time.** One frame can flip between emotions. Purrari averages the scores of the main face over a window you choose (0 to 3 seconds) and shows both labels, the per-frame one and the averaged one, with a count of how often each one changed. The coach decides on the averaged emotion.
- **Low confidence means "unsure".** The coach treats an emotion below a confidence you choose as unclear, and waits.
- **End-to-end delay.** "Camera to screen" (Live camera) and "camera to advice" (Coach) are measured from the moment a frame is grabbed to the moment its result is drawn, so they include everything, not only the model.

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

1. Get the dataset into one of two layouts:
   - **YOLO format**: images with one `.txt` label file each, and a `data.yaml` that lists the class names. The model in this project was trained on [Emotion recognition, version 3](https://universe.roboflow.com/alaa-haitham/emotion-recognition-rjl9w-ykhyk/dataset/3) from Roboflow Universe.
   - **One folder per emotion**: `happy/`, `sad/`, `angry/` … directly in the dataset folder or inside `test/`, `valid/`, `train/`. Every image is then one face, and its emotion is the name of its folder. Many public emotion datasets come this way.
2. Open the **Evaluation** tab, choose the `data.yaml` or the folder, pick the split (`test`), say what the set is (see below) and press **Run evaluation**.
3. **Save report…** writes everything to one folder (see [Saved files](#saved-files)).

Class names are matched by name, not by number, so a dataset that lists the emotions in another order, or spells them `angry` or `surprised`, still lines up with the model. Images of a class the model does not have (for example `contempt`) are left out, and the report says so.

### The test split and an independent test set

A model usually does better on the test split of its own training data than on pictures from somewhere else. To measure that, evaluate two sets and tell Purrari which is which with **This is the**:

- **test split of the training data**: held out from training, but from the same collection,
- **independent test set**: a labeled dataset that was not used to train or tune the model.

The **Both test sets** page then shows the two side by side: accuracy per emotion with 95% intervals, and the difference in percentage points with its own interval (Newcombe's method). You do not have to run both in one session: **Load saved report…** takes the `summary.json` of an earlier report. Before you call a set independent, check that it does not share images with the training data.

### How the numbers are computed

- **Detections.** The model's boxes with confidence above the threshold (default 0.25), at image size 640, one image at a time.
- **Matching.** A detection belongs to a labeled face when their boxes overlap with IoU above the threshold (default 0.45). Each detection keeps the face it overlaps most and each face keeps its best detection, so one face gets at most one detection. This is the rule of the Ultralytics confusion matrix; a unit test checks that Purrari produces the identical matrix.
- **Matching without boxes.** In a one-folder-per-emotion dataset there is no box to compare with. The whole image counts as the face, and the detection with the highest confidence gives the predicted emotion. An image without any detection is a missed face. Further detections in the same image cannot be judged and are not counted.
- **Correct.** The face has a matching detection with the right emotion. A face that was not detected and a face with the wrong emotion are both errors.
- **Overall accuracy.** Correct faces divided by all labeled faces.
- **Average per-emotion accuracy.** The accuracy of each emotion, averaged, so every emotion counts the same however many faces it has.
- **95% interval.** The Wilson score interval. It shows how far an accuracy could move with another test sample of the same size. An emotion with few test faces gets a wide interval.
- **Baselines.** Always answering the most common emotion, and guessing one of the emotions at random. The accuracy chart draws the first one as a dashed line.
- **Precision and F1** per emotion, in the table: of all detections given an emotion, the share that was right.
- **Time per image.** Wall-clock time of one model call (preprocessing, inference, postprocessing) after one warm-up call: median, mean and 95th percentile. Reading the image from disk is not included.

The defaults (confidence 0.25, IoU 0.45) are the ones Ultralytics uses for the confusion matrix in `model.val()`, so the matrix can be compared with the one from the training notebook. Both can be changed before a run, for example to IoU 0.5.

## The coach

The **Coach** tab is the webcam prototype: camera frame → emotion and confidence → interaction state → agent → one recommended action on screen. Press **Start coach**, sit close to the camera (or use **Zoom**), and use **Continue** and **Stop** to say what the person says.

**Which agent decides.** The switch next to **Decided by** chooses between **Uniform-cost search** (the default) and **If-then rules**. The chosen agent's action is the one shown large and the one taken at each step. The other agent gets the same input and is shown below it for comparison, marked "same" or "differs". You can switch at any time, also in the middle of an exchange: the steps so far stay, and the table and the session log record which agent decided each step.

**Logging the actions.** Two options, **Log the actions of** *Uniform-cost search* and *If-then rules*, choose whose actions are written down. Both are on at the start.

- An agent that is switched off shows "not logged" in the steps table and in the saved log, from the next step on. Steps already written stay as they are.
- The action taken is the action of the agent that decided, so it is "not logged" too when that agent is switched off.
- The two agents are compared only at steps where both are logged.
- With both options off, steps are still taken but nothing is written. Step numbers keep counting, so a gap in the numbers shows steps that were not logged.

**Save session log…** (after **Stop coach**) asks where to put the log and writes it as a text file (`.txt`). The file starts with the model, the settings, the counts and the timing, and then has a few lines for every logged step, in this form (the values are only an example):

```
Step 3 | exchange 1 | 4.7 s | timer
  State: greeting stage, Fear 62% (looks uneasy), the person said nothing, 1 question without an answer, 1 wait since the last one.
  Uniform-cost search: wait. Plan: wait > continue x3, cost 4.
  If-then rules: ask permission (differs from the search).
  Decided by uniform-cost search. Action taken: wait. Camera to advice: 63 ms.
```

The exchange moves in steps (every 3 seconds by default, or with **Step now**). At each step the action of the deciding agent counts as taken. A press on Continue or Stop is a step of its own, at once.

**State.** What both agents may use:

| Part | Values |
|---|---|
| Stage of the exchange | greeting, conversation, closing, finished |
| How the person looks | at ease, uneasy or unsure, from the averaged emotion and its confidence |
| What the person said | nothing, Continue or Stop (the last press not yet acted on) |
| Open question | how many questions at this stage got no answer, and how many waits since the last one |

**Actions.** Wait, ask permission, continue (to the next stage), end.

**Search agent.** Uniform-cost search finds the cheapest sequence of actions that finishes every stage or ends the exchange, and recommends its first action. It plans again on every frame and after every press.

- *Cost.* Every action costs 1. Asking again costs extra for every question still unanswered. Ending without a Stop press costs extra, plus 1 for every stage left undone.
- *What is allowed.* Continuing needs the person to look at ease or to have pressed Continue. After Stop the only action is end; after Continue the only action is continue. So a press overrides the plan.
- *What the plan assumes.* A question is answered on the next wait while it is fresh, an unclear expression clears up after a wait, and a person who was allowed to go on stays at ease. When the camera or a button shows something else, the agent plans again.
- *Ties.* Between plans of equal cost, the one with the gentler first action wins: wait, ask, continue, end.

With the default costs this gives: an uneasy face at the greeting → ask permission; still uneasy and no answer → wait (asking again costs more); still no answer after two waits → ask once more; again no answer → end. The **Why** panel shows the comparison the search made: the cost of the cheapest plan for each possible first action. It stays on screen, headed "Search agent, for comparison", when the if-then rules decide.

**If-then rules (the baseline).** The same input, no look-ahead and no memory of what was already done:

1. Stop was pressed: end.
2. Continue was pressed: continue.
3. The expression is unclear (no face, low confidence, or an emotion in the "unsure" group): wait.
4. The person looks uneasy: ask permission.
5. Otherwise: continue.

Because the rules have no memory, an exchange they decide never ends on its own with a person who stays uneasy and does not answer: they ask at every step. The search agent asks, waits, asks once more and then ends.

**Settings.** **Planner settings…** changes which emotion counts as at ease, uneasy or unsure, the confidence needed to trust an emotion (default 0.40), the cost of asking again (2), the number of waits until a question counts as unanswered (2) and the cost of ending early (4). **Save as my defaults** writes them to `planner_settings.json`.

> **These defaults are placeholders.** The emotion groups (Happy and Neutral at ease; Sad, Anger, Disgust and Fear uneasy; Surprise unsure) and the costs were chosen so that the agent behaves sensibly. They are not taken from a psychology source. Set them from the rubric you choose, and report the values you used.

## Action comparison

The **Action comparison** tab runs both agents on scripted scenarios and counts how often each one recommends the action a reference rubric calls for.

A scenario file is YAML. Each step says what the camera would show, whether the person pressed a button, and the reference action:

```yaml
rubric:
  name: Name of your rubric
  source: The psychology source the reference actions come from
scenarios:
  - name: Uneasy at the greeting
    steps:
      - {emotion: fear, confidence: 0.80, reference: ask permission}
      - {emotion: fear, confidence: 0.78, reference: wait}
      - {emotion: fear, confidence: 0.75, person: continue, reference: continue}
      - {emotion: Happy, confidence: 0.85, reference: continue}
```

`emotion` can be `none` (no face). `person` is `continue` or `stop`. `reference` is `wait`, `ask permission`, `continue` or `end`; a step without one is shown but not scored. `stage` (optional) sets the stage of a step by hand.

**Open example** loads [`scenarios/example_scenarios.yaml`](scenarios/example_scenarios.yaml). That file only shows the format: it holds five reference actions, and a rubric still has to supply the rest. You can set the reference action of a step in the window and write the result with **Save scenarios…**.

### How the comparison is made

- **Same input.** Both agents get the same emotion, confidence, stage and press at every step.
- **Same history.** Each step is judged in the situation the script describes: which stage it is and whether a question was already asked follow from the reference actions up to that step. Where a step has no reference action, the search agent's action carries the story on.
- **Agreement.** The share of scored steps where the agent's action is the reference action, with a Wilson 95% interval. It measures the match with the chosen rubric, not clinical validity.
- **Paired comparison.** Both agents are judged on the same steps, so only steps where exactly one of them matches the reference can tell them apart. The exact McNemar test says how likely a split at least this uneven is when both agents are equally good.

The tab warns when the file names no source, when steps have no reference action, and when there are fewer than 30 scored steps.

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
| | `test_set_comparison.csv`, `test_set_comparison.png` | The two test sets side by side (only when both are known) |
| Action comparison | `action_comparison_report.md` | The report: agreement of both agents, the paired comparison, every step, the method |
| | `summary.json`, `steps.csv`, `by_reference_action.csv` | The numbers behind it |
| | `agreement.png` | The agreement chart at print resolution |
| | `scenarios.yaml`, `planner_settings.json` | The exact scenarios and settings that were compared |
| Coach | Session log, a `.txt` file in a place you choose | For every logged step: stage, emotion, which agent decided, the action taken, the actions of the agents you chose to log, the plan and its cost, the delay |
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
├── planner.py           Interaction state, uniform-cost search, if-then rules
├── coach_log.py         What the Coach writes down for a step, and its text log
├── scenarios.py         Scripted scenarios, action comparison and its report
├── smoothing.py         Averaging over time, label-change counter
├── training_log.py      Training history from the weights file or results.csv
├── charts.py            Confusion matrix, accuracy chart, training curves
├── drawing.py           Boxes and labels on a frame
├── video.py             Camera and video thread
├── theme.py             Colors, fonts, display scale
└── ui/                  One file per tab, plus shared widgets
scenarios/               Example scenario file
tests/                   Unit tests
tools/make_icon.py       Draws the application icon
```

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .
```

The tests cover box matching (including equality with the Ultralytics confusion matrix on random data), the metrics, the Wilson interval, dataset and label reading in both layouts, class-name mapping, the comparison of two test sets, averaging over time and the training-history reader. For the coach they cover the state, the if-then rules, the overrides, the worked example (uneasy at the greeting: ask, then wait), a check of uniform-cost search against trying every action sequence, an exchange decided by each agent, the Coach's text log with one or both agents logged, and the action comparison with its report files.

## Limits

- **Close-up faces.** The emotion model was trained on portraits in which the face fills most of the picture. In a quick check it found a frontal face that filled about 40% or more of the picture's height and missed it at 30% or less. Sit close to the camera or raise **Zoom** (it keeps the middle of the frame), and expect "no face" on wide photos.
- **The coach is a prototype.** One person, scripted exchanges, on a PC webcam. Its emotion groups and costs are placeholders until a rubric sets them, and a facial expression is not a reliable measure of what a person feels. Do not use it to make decisions about people.
- **Steps, not actions.** Nothing checks that the recommended action was really carried out. In the Coach tab the action of the agent that decides simply counts as taken at each step.
- The emotion colors are told apart by their labels as well as by color; some pairs are close for color-blind viewers, so every colored mark has its name next to it.
- "Confidence per emotion" shows, for the main face, the highest confidence the model gave to each emotion among its overlapping boxes. These are detector confidences, not probabilities that add up to 100%.
- A model with more than 12 classes gets tables but no confusion-matrix chart.
- Tested on Ubuntu with X11 and XWayland. Nothing is Linux-only by design, but Windows and macOS are untested.

## AI use

The application code in this repository was written with Claude Code (Anthropic) under the author's direction. The application does not generate or change results: every number it shows is computed at run time from the model's own outputs and the labels, scenarios and reference actions you give it. The coach's default emotion groups and costs were chosen while the code was written and are not taken from a psychology source.

## Credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), used for the model and for inference.
- [Emotion recognition dataset](https://universe.roboflow.com/alaa-haitham/emotion-recognition-rjl9w-ykhyk) on Roboflow Universe, used to train and test the model.
