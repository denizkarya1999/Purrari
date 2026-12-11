<img src="assets/icon-64.png" alt="Purrari icon" width="64" height="64">

# Purrari Face-Based Emotion Detection

A desktop application that shows and measures what a **YOLO26m face-emotion detector** does: live on a webcam, on your own images and videos, on photos you choose and on a labeled test set. On top of the detector it runs a small **interaction coach** that turns the emotion it sees into one recommended action, planned with uniform-cost search and compared with an if-then baseline. Built with Python, Tkinter and [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/).

The model finds each face and names one of seven emotions: **Happy, Neutral, Sad, Surprise, Anger, Disgust, Fear**. Purrari is the results-and-evaluation tool of a course project: its job is to make the behavior of the model and of the coach visible, and to produce the tables and figures a results section needs.

By [denizkarya1999](https://github.com/denizkarya1999) · [personal website](https://denizkarya1999.github.io/)

## What it does

| Tab | What you see |
|---|---|
| **Coach** | The webcam prototype of the interaction coach: the recommended action on screen, the plan and its cost, the interaction state, and **Continue** and **Stop** buttons for what the person says. Both agents, uniform-cost search and the if-then rules, decide at every step, each in its own exchange. A switch chooses whose advice is shown large. |
| **Action comparison** | Reads a log saved in the Coach tab or from a video and puts the two agents side by side: how each agent's own exchange went, how often they decided on the same action, where they differ, how each one reached its action at every step, and the action-comparison report. |
| **Live YOLOv26m Inference** | Real-time detection on a webcam. The current emotion, the confidence for each of the seven emotions, a 30-second timeline, and session numbers: frames per second, camera-to-screen delay, model time. |
| **Local File Inference with Actions** | Detection on images, folders of images and videos you choose. For a video, both agents decide on an action at every step, and the steps are saved as a text file like the Coach's. Also a table of the faces in each image, a summary over all files, a per-frame timeline for videos, CSV export and annotated images. |
| **Local Inference with YOLOv26m** | Runs the model on several photos at once, or on a labeled test set. Every photo is shown with the boxes the model drew, and next to it the results for that photo: each face with its emotion, confidence and box size, the confidence for each of the seven emotions, and the time. For photos with labels also the accuracy, overall and per emotion with 95% confidence intervals, a confusion matrix, baselines, time per image, and a written description of the experimental setting. |
| **About** | The version, what the application was developed for, the developer and the release date. |

The window opens on the **Coach** tab. The tab titles write the model's name as YOLOv26m; it is the medium model of Ultralytics YOLO26.

The window is dark. Charts that are saved with a report are light, because a report is read on a white page.

## Screenshots

**The faces in these screenshots are drawings** (Noto Color Emoji), used so that no person is shown. They were picked among drawings that the model happens to read as intended. The model was trained on photos of faces, so the labels and percentages in the screenshots say nothing about how accurate it is.

| | |
|---|---|
| ![Coach tab](Screenshots/coach.png) **Coach** | ![Action comparison tab](Screenshots/action_comparison.png) **Action comparison** |
| ![Live YOLOv26m Inference tab](Screenshots/live_yolov26m_inference.png) **Live YOLOv26m Inference** | ![Local File Inference with Actions tab with a video](Screenshots/local_file_inference_with_actions.png) **Local File Inference with Actions**, a video |
| ![Local Inference with YOLOv26m tab with chosen photos](Screenshots/local_inference_with_yolov26m.png) **Local Inference with YOLOv26m**, chosen photos | ![Local File Inference with Actions tab with images](Screenshots/local_file_inference_images.png) **Local File Inference with Actions**, images |
| ![Summary page of the Action comparison tab](Screenshots/action_comparison_summary.png) **Action comparison**, the summary | ![Planner settings dialog](Screenshots/planner_settings.png) **Planner settings** |
| ![About tab](Screenshots/about.png) **About** | |

The camera in the Coach and Live screenshots is a clip of these drawings (`--camera` takes a video file), and the session shown is short, so the numbers of the action comparison are an example of the layout and not a result.

Three ideas from the project proposal are built into the live tabs:

- **Averaging over time.** One frame can flip between emotions. Purrari averages the scores of the main face over a window you choose (0 to 3 seconds) and shows both labels, the per-frame one and the averaged one, with a count of how often each one changed. The coach decides on the averaged emotion.
- **Low confidence means "unsure".** The coach treats an emotion below a confidence you choose as unclear, and waits.
- **End-to-end delay.** "Camera to screen" (Live YOLOv26m Inference) and "camera to advice" (Coach) are measured from the moment a frame is grabbed to the moment its result is drawn, so they include everything, not only the model.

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

`pip` installs PyTorch together with Ultralytics, which is pinned to version 8.4.56. An NVIDIA GPU is used when PyTorch can see one; otherwise the model runs on the CPU. You can force the CPU with the **Device** box in the window.

On a Raspberry Pi or another 64-bit ARM computer, `pip` also installs ONNX Runtime, which runs the model there (see [Raspberry Pi](#raspberry-pi)).

## Add the model

The trained weights, `yolo26m_emotion_best.pt`, are not stored in this repository. Put the file into the `models/` folder.

Purrari loads the weights it finds in `models/` at start. You can also pick any file with **Load model…**.

Purrari accepts Ultralytics `.pt` weights and TorchScript exports. ONNX files can be chosen too; the only ONNX path that has been run is the export Purrari makes itself on a Raspberry Pi. If you load a model that is not an emotion model, the window says so and still shows that model's own classes.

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

## Raspberry Pi

On a 64-bit ARM computer without a GPU, PyTorch is slow for a model of this size. There Purrari exports the `.pt` weights to ONNX the first time they are loaded and runs the export with ONNX Runtime. The status bar and the line under the model's name say so, and a saved report names ONNX Runtime under `software`.

Measured on a Raspberry Pi 5 (16 GB, four cores, no GPU) with `yolo26m_emotion_best.pt`, a 640×480 frame, Ultralytics 8.4.56, PyTorch 2.12.0 and ONNX Runtime 1.32.0:

| | Time per frame (median of 6) |
|---|---|
| PyTorch | 2.83 s |
| ONNX Runtime | 1.08 s |

- **Same results.** The export keeps the input shape free, so the model gets the same pixels as in PyTorch. On 14 test images (two sample photos, also resized, zoomed and cropped), both returned the same 13 boxes with the same emotions; confidences differed by at most 0.000001 and box corners by less than 0.001 px. Only one of those images held a face close enough to be shown, so this checks that the numbers agree, not how accurate the model is. The test-set evaluation has not been repeated on a Raspberry Pi.
- **First load.** The export takes about 25 seconds once per weights file. It is kept in `outputs/.cache/` (82 MB, about twice the size of the weights) under a name that carries a hash of the weights, so retrained weights get a new export and the old one is removed.
- **If it fails.** When the export cannot be made or opened, the model runs in PyTorch and the status bar says why.
- **Turning it off.** Set `ARM_CPU_EXPORT = False` in `purrari/config.py`.

At about one second per frame, the live view on a Raspberry Pi 5 shows roughly one new frame per second. Nothing in the measurements above was taken with a camera.

## Run the model on photos

Open the **Local Inference with YOLOv26m** tab and press **Choose photos…**. Pick as many photos as you like in the dialog. The model runs on them at once and the **Photos** page shows the first one. The page has three parts:

- **The list** of all photos, each with its label (if it has one) and what the model said. **Show** narrows the list to the errors.
- **The picture** of the selected photo with the boxes the model drew, each with its emotion and confidence. A labeled face is outlined in white.
- **Results for this photo**: the file name, its size in pixels and the time the model took; one row per face with the emotion, the confidence, the size of the box and the true emotion (rows with an error are highlighted); and the confidence for each of the seven emotions for the largest face.

The other pages hold the numbers over all photos: **Accuracy** (the headline numbers and the per-emotion table), **Charts** (the confusion matrix and the accuracy per emotion), **Both test sets** and **Experimental setting**. A line above the list gives the run in short: how many photos, how many labeled faces were right, and the time per photo.

Photos can come with labels or without:

- **Without labels.** The model's answers are listed. There is no accuracy, because nothing says what the right answer is.
- **In a folder named after an emotion** (`happy/`, `sad/`, `angry/` …). The folder name is the label of every photo in it.
- **With a YOLO label file** (a `.txt` file per photo, and a `data.yaml` with the class names up to three folders above). The boxes and emotions in the file are the labels.

Photos with labels are measured against them, as in a test set. Photos without a label are run and listed, but count in no number. **Open folder…** takes all photos of a folder.

## Evaluate on a test set

1. Get the dataset into one of two layouts:
   - **YOLO format**: images with one `.txt` label file each, and a `data.yaml` that lists the class names. The model in this project was trained on [Emotion recognition, version 3](https://universe.roboflow.com/alaa-haitham/emotion-recognition-rjl9w-ykhyk/dataset/3) from Roboflow Universe.
   - **One folder per emotion**: `happy/`, `sad/`, `angry/` … directly in the dataset folder or inside `test/`, `valid/`, `train/`. Every image is then one face, and its emotion is the name of its folder. Many public emotion datasets come this way.
2. Open the **Local Inference with YOLOv26m** tab, choose the `data.yaml` (**Open data.yaml…**) or the folder (**Open folder…**), pick the split (`test`), say what the set is (see below) and press **Run evaluation**. After a run on more than 50 photos the tab opens the **Accuracy** page, and the **Photos** page lists the errors first.
3. **Save report…** writes everything to one folder (see [Saved files](#saved-files)).

Class names are matched by name, not by number, so a dataset that lists the emotions in another order, or spells them `angry` or `surprised`, still lines up with the model. Images of a class the model does not have (for example `contempt`) are left out, and the report says so.

### The test split and an independent test set

A model usually does better on the test split of its own training data than on pictures from somewhere else. To measure that, evaluate two sets and tell Purrari which is which with **This is the**:

- **test split of the training data**: held out from training, but from the same collection,
- **independent test set**: a labeled dataset that was not used to train or tune the model.

The **Both test sets** page then shows the two side by side: accuracy per emotion with 95% intervals, and the difference in percentage points with its own interval (Newcombe's method). You do not have to run both in one session: **Load saved report…** takes the `summary.json` of an earlier report. Before you call a set independent, check that it does not share images with the training data.

### How the numbers are computed

- **Detections.** The model's boxes with confidence above the threshold (default 0.25), at image size 640, one image at a time, as `model.predict()` returns them. Where boxes overlap on the same face (IoU of 0.5 or more), only the most confident one is kept, as in the live view.
- **Matching.** A detection belongs to a labeled face when their boxes overlap with IoU above the threshold (default 0.45). Each detection keeps the face it overlaps most and each face keeps its best detection, so one face gets at most one detection. This is the rule of the Ultralytics confusion matrix; a unit test checks that Purrari produces the identical matrix from the same detections. The rule is that of Ultralytics 8.4.56, the version `requirements.txt` pins; with Ultralytics 8.4.233 the same test fails, because that version matches differently.
- **Matching without boxes.** In a one-folder-per-emotion dataset there is no box to compare with. The whole image counts as the face, and the detection with the highest confidence gives the predicted emotion. An image without any detection is a missed face. Further detections in the same image cannot be judged and are not counted.
- **Correct.** The face has a matching detection with the right emotion. A face that was not detected and a face with the wrong emotion are both errors.
- **Overall accuracy.** Correct faces divided by all labeled faces.
- **Average per-emotion accuracy.** The accuracy of each emotion, averaged, so every emotion counts the same however many faces it has.
- **95% interval.** The Wilson score interval. It shows how far an accuracy could move with another test sample of the same size. An emotion with few test faces gets a wide interval.
- **Baselines.** Always answering the most common emotion, and guessing one of the emotions at random. The accuracy chart draws the first one as a dashed line.
- **Precision and F1** per emotion, in the table: of all detections given an emotion, the share that was right.
- **Time per image.** Wall-clock time of one model call (preprocessing, inference, postprocessing) after one warm-up call: median, mean and 95th percentile. Reading the image from disk is not included.

The defaults (confidence 0.25, IoU 0.45) are the ones Ultralytics uses for the confusion matrix in `model.val()`. Both can be changed before a run, for example to IoU 0.5.

**The numbers are not those of `model.val()`.** The matching rule is the same, but the detections are not:

- **Image size.** With its default `rect=True`, `model.val()` pads the images: 640 × 640 becomes 672 × 672. Purrari runs the model at 640, as `model.predict()` does.
- **A second emotion on one face.** `model.val()` lists a box once for every emotion that scores above the threshold, so a face can get a second, weaker emotion. That one counts as an extra detection, and it can take the face in the matching. In Purrari a face keeps one box with one emotion.

Measured on the test split of the training data (1,301 labeled faces, confidence 0.25, IoU 0.45, Ultralytics 8.4.56):

| Run | Correct | Missed | Extra detections |
|---|---|---|---|
| Purrari | 772 | 24 | 3 |
| `model.val()` | 769 | 15 | 337 |
| `model.val(rect=False)`, no padding | 744 | 24 | 313 |

So a number from the training notebook's `model.val()` and a number from Purrari are not the same measurement. Say which one a reported number comes from, and use the same one for every test set you compare.

In a YOLO dataset an image without a label file counts as an image without a face, as YOLO reads it. Only when every label file is missing, or the photos were chosen one by one, do images without a file count as photos without a label.

## The coach

The **Coach** tab is the webcam prototype: camera frame → emotion and confidence → interaction state → agent → one recommended action on screen. Press **Start coach**, sit close to the camera (or use **Zoom**), and use **Continue** and **Stop** to say what the person says.

**Both agents decide, each apart from the other.** Uniform-cost search and the if-then rules each run their own exchange. Both get the same camera input and the same **Continue** and **Stop** presses. At every step each agent decides in the state of its own exchange, and its own action is taken there. So after the agents differ, each one goes on from the state its own choice led to: one may still be at the greeting, with three questions asked, while the other has ended its exchange.

- The switch next to **Advice from** chooses whose advice is shown large: **Uniform-cost search** (the default) or **If-then rules**. The state card shows that agent's exchange. The other agent is shown below it, marked "same" or "differs". Switching changes what is on screen, not what the agents do.
- The steps table has, for each agent, the stage of its own exchange and its action.
- When one agent's exchange is over, the other goes on. The steps stop when both are over. **Restart exchange** starts a new exchange for both.

**Logging the actions.** Two options, **Log the actions of** *Uniform-cost search* and *If-then rules*, choose whose actions are written down. Both are on at the start.

- An agent that is switched off shows "not logged" in the steps table and in the saved log, from the next step on. Steps already written stay as they are. It still runs its exchange.
- The two agents are compared only at steps where both are logged and both decided on an action.
- A step at which no logged agent decided on an action is not written. Step numbers keep counting, so a gap in the numbers shows steps that were not logged.

**Save session log…** (after **Stop coach**) asks where to put the log and writes it as a text file (`.txt`). The file starts with the model, the settings, the counts, the timing and a description of how each agent decides. Then it has one block for every logged step: what the camera showed, and then each agent apart from the other, with the state of its own exchange, the action it decided on and how it got there. This is the file the **Action comparison** tab reads. A block looks like this (the values are only an example):

```
Step 3 | exchange 1 | 3.0 s | timer
  Emotion: Fear 62%, looks uneasy
  Person said: nothing
  Uniform-cost search: wait
    Stage: greeting
    Questions without an answer: 1, waits since the last one: 1
    Plan: wait (1) > continue (1) x3 = cost 4
    Cheapest plan by first action: wait 4 | ask permission 7 | continue not allowed | end 8
    Reason: A question is waiting for an answer. Asking again now would cost more than waiting.
    States expanded: 21
  If-then rules: ask permission
    Stage: greeting
    Questions without an answer: 2, waits since the last one: 0
    Rule 1, Stop was pressed: no
    Rule 2, Continue was pressed: no
    Rule 3, the expression is unclear: no
    Rule 4, the person looks uneasy: yes, so ask permission
  Agents: differ
  On screen: uniform-cost search
  Camera to advice: 62 ms
```

In this example the search asked once and is waiting, while the rules have already asked twice: the two exchanges are no longer in the same state. When an action ends an agent's exchange, a line `Its exchange after this action: ended` (or `finished`, when every stage is done) follows. At later steps that agent's line reads `exchange ended` while the other agent goes on.

How to read the lines under each agent:

- **Stage** and **Questions without an answer** are the state of that agent's own exchange when it decided.
- **Uniform-cost search.** *Plan* is the cheapest sequence of actions from this state to the goal, with the cost of each action in brackets. *Cheapest plan by first action* is the cost of the best plan that starts with each of the four actions, so it shows by how much the chosen action won. *States expanded* is how many states the search took off its queue.
- **If-then rules.** Every rule that was tried, in order, up to the first one that held.

The exchange moves in steps (every 3 seconds by default, or with **Step now**). At each step every agent's own action counts as taken in its own exchange. A press on Continue or Stop is a step of its own, at once, for both agents.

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

With the default costs this gives: an uneasy face at the greeting → ask permission; still uneasy and no answer → wait (asking again costs more); still no answer after two waits → ask once more; again no answer → end. The **Why** panel shows the comparison the search made: the cost of the cheapest plan for each possible first action. It stays on screen, headed "Search agent, in its own exchange", when the advice of the if-then rules is shown.

**If-then rules (the baseline).** The same input, no look-ahead and no memory of what was already done:

1. Stop was pressed: end.
2. Continue was pressed: continue.
3. The expression is unclear (no face, low confidence, or an emotion in the "unsure" group): wait.
4. The person looks uneasy: ask permission.
5. Otherwise: continue.

Because the rules have no memory, an exchange they decide never ends on its own with a person who stays uneasy and does not answer: they ask at every step. The search agent asks, waits, asks once more and then ends.

**Settings.** **Planner settings…** changes which emotion counts as at ease, uneasy or unsure, the confidence needed to trust an emotion (default 0.40), the cost of asking again (2), the number of waits until a question counts as unanswered (2) and the cost of ending early (4). **Save as my defaults** writes them to `planner_settings.json`.

> **These defaults are placeholders.** The emotion groups (Happy and Neutral at ease; Sad, Anger, Disgust and Fear uneasy; Surprise unsure) and the costs were chosen so that the agent behaves sensibly. They are not taken from a psychology source. Set them from the rubric you choose, and report the values you used.

## Actions on a video

The **Local File Inference with Actions** tab does for a video what the Coach does for the camera. **Open video…** plays the video and analyses every frame. Under the picture, **Actions of both agents** shows what uniform-cost search and the if-then rules decide, each in its own exchange, and lists every step.

- **The input.** Both agents get the emotion of the main face, averaged over 1 second of the video.
- **Steps.** A step is taken every 3 seconds of the video (**Step every**, 1 to 10 seconds). The clock is the video's own, so the same video with the same settings gives the same steps on a slow and on a fast computer.
- **Nobody presses a button.** A video cannot answer, so the person says nothing at any step.
- **New exchanges.** When the exchange of either agent is over, a new exchange begins for both with the next step. Otherwise the if-then rules, which never end an exchange with an uneasy person who does not answer, would go on alone. A jump in the video (dragging the position) also begins a new exchange.
- **Save action log…** asks where to put the log and writes it as a text file (`.txt`) in the same form as the Coach's session log. A step has no `On screen` and no `Camera to advice` line, because the person in the video saw no advice. The **Action comparison** tab reads this file.

Playing a video again after its end starts a new log. The planner settings of the Coach apply here too.

## Action comparison

The **Action comparison** tab puts the two agents side by side over the steps of a Coach session or of a video. **Open log…** takes a log saved with **Save session log…** (Coach) or **Save action log…** (video). Log the actions of both agents in the Coach tab: a step at which only one agent decided is listed but not compared.

- **Steps.** Every logged step with, for each agent, the stage of its own exchange and its action. Rows where the agents differ are yellow. Select a step to read how each agent reached its action, as it stands in the log.
- **Summary.** A table of the steps by the action of each agent (rows: uniform-cost search, columns: if-then rules), and the written report.
- **Save report…** writes the report and the numbers behind it to a folder you choose.

### How the comparison is made

- **Same input, separate exchanges.** Both agents get the same camera or video input and the same presses. Each decides in the state of its own exchange, and its own action is taken there.
- **Each agent's own exchange.** For every exchange and agent: the actions it took in order, how many of each, the stage it reached, and whether its exchange ended, finished or was still going at the last logged step.
- **Same action.** The share of compared steps at which both agents decided on the same action, with a Wilson 95% interval. A step is compared when both agents decided on an action at it. After the agents differ they may stand in different states, so this is a comparison at the same moment, not in the same state. The interval treats the steps as independent, which the steps of one exchange are not, so it is a rough guide.
- **What each agent chose.** How often each agent chose each action, the same-action share by how the person looks, and which rule decided for the if-then rules.
- **One person, one advice on screen.** The person in front of the camera saw the advice of one agent only (the line `On screen` in the log). The exchange of the other agent assumes the person would have looked and pressed the same. The person in a video saw no advice at all, so there both exchanges assume that the person would have looked the same.

The tab warns when at no step both agents decided, when steps with one agent only are left out, and when fewer than 30 steps were compared.

### Reference actions (optional)

To score an agent against a rubric, add a `Reference action:` line under that agent in the log with a text editor, indented like its other lines:

```
  Uniform-cost search: wait
    Stage: greeting
    Questions without an answer: 1, waits since the last one: 1
    Reference action: wait
```

The value is `wait`, `ask permission`, `continue` or `end`. Each agent has its own reference action, because after the agents differ the right action can differ too. The tab then also shows how often each agent matches its reference action, with a Wilson 95% interval, and an exact McNemar test on the steps where exactly one agent matches. Agreement measures the match with the rubric you chose, not clinical validity, so name the rubric and its source wherever you report these numbers.

## Saved files

Everything is saved only when you ask for it, by default under `outputs/`. The one exception is `outputs/.cache/`, where Purrari keeps the ONNX export it makes on a Raspberry Pi; that folder can be deleted at any time.

| From | File | Content |
|---|---|---|
| Local Inference with YOLOv26m | `summary.json` | Settings, accuracies with intervals, error counts, baselines, timing |
| | `per_emotion.csv` | Faces, correct, accuracy, interval, precision and F1 per emotion |
| | `confusion_matrix.csv` | Counts, rows = predicted, columns = true |
| | `predictions.csv` | One row per labeled face and per extra detection, and one per detection in a photo without a label |
| | `confusion_matrix.png`, `accuracy_per_emotion.png` | The two charts at print resolution (only when there are labeled faces) |
| | `experimental_setting.txt` | The description shown in the window |
| | `test_set_comparison.csv`, `test_set_comparison.png` | The two test sets side by side (only when both are known) |
| Action comparison | `action_comparison_report.md` | The report: each agent's own exchange, how often the agents decided on the same action, where they differ and how each one decided there, every step, the method |
| | `summary.json`, `steps.csv` | The numbers behind it, and one row per logged step |
| | `actions_of_both_agents.png` | The table of steps by the action of each agent, at print resolution |
| | `session_log.txt` | A copy of the log that was compared |
| Coach | Session log, a `.txt` file in a place you choose | The settings and how each agent decides, then for every logged step: what the camera showed, and for each agent you chose to log the state of its own exchange, its action and how it was reached; whose advice was on screen; the delay |
| Local File Inference with Actions | Action log of a video, a `.txt` file in a place you choose | The same form as the Coach's session log: the video and the settings, then for every step what the video showed and, for each agent, the state of its own exchange, its action and how it was reached |
| | CSV of all faces, annotated images | |
| Live YOLOv26m Inference | Snapshot, session log (one row per frame) | |

## Project layout

```text
main.py                  Start the application
purrari/
├── app.py               Main window, model loading, tabs
├── detector.py          Ultralytics wrapper: detections, per-emotion scores, the ONNX export on ARM
├── evaluation.py        Photos and test sets: loading, matching, metrics, report files
├── planner.py           Interaction state, uniform-cost search, if-then rules
├── session.py           Both agents on the same input, each in its own exchange (camera or video)
├── coach_log.py         The session log: writing a step down and reading the file back
├── comparison.py        Action comparison from a session log, and its report
├── smoothing.py         Averaging over time, label-change counter
├── charts.py            Confusion matrix, accuracy chart, test-set comparison, agent table
├── drawing.py           Boxes and labels on a frame
├── video.py             Camera and video thread
├── theme.py             The dark colors, the light ones for saved charts, fonts, display scale
└── ui/                  One file per tab, plus shared widgets and the steps table
tests/                   Unit tests
tools/make_icon.py       Draws the application icon
```

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .
```

The tests cover box matching (including equality with the Ultralytics confusion matrix on random data), the metrics, the Wilson interval, dataset and label reading in both layouts, class-name mapping, photos chosen one by one with and without labels, the results of one photo face by face, the comparison of two test sets, averaging over time, and when the model runs as an ONNX export and how the cached export is named. For the coach they cover the state, the if-then rules, the overrides, the worked example (uneasy at the greeting: ask, then wait), a check of uniform-cost search against trying every action sequence, the exchange each agent runs on its own decisions, the two exchanges drifting apart after the agents differ, how each agent reports its decision, the session log with one or both agents logged, reading a log back exactly as it was written, a session without the window (steps, new exchanges, the rule that a video begins a new exchange for both agents when either one is over, a step of a video without an `On screen` line), and the action comparison with its report files.

## Limits

- **Close-up faces.** The emotion model was trained on portraits in which the face fills most of the picture. In a quick check it found a frontal face that filled about 40% or more of the picture's height and missed it at 30% or less. Sit close to the camera or raise **Zoom** (it keeps the middle of the frame), and expect "no face" on wide photos.
- **The coach is a prototype.** One person, short exchanges, on a PC webcam. Its emotion groups and costs are placeholders until a rubric sets them, and a facial expression is not a reliable measure of what a person feels. Do not use it to make decisions about people.
- **Steps, not actions.** Nothing checks that the recommended action was really carried out. In the Coach tab each agent's action simply counts as taken in its own exchange at each step. The person sees the advice of one agent only, so the other agent's exchange assumes the person would have reacted the same.
- **A video cannot answer.** The actions on a video show what each agent would decide from the faces alone. No question is ever answered there, so the exchanges go differently from one with a person in front of the camera.
- **File dialogs.** The dialogs for opening and saving files are Tk's own and keep a white file list in the dark window.
- The emotion colors are told apart by their labels as well as by color; some pairs are close for color-blind viewers, so every colored mark has its name next to it.
- "Confidence per emotion" shows, for the main face, the highest confidence the model gave to each emotion among its overlapping boxes. These are detector confidences, not probabilities that add up to 100%.
- A model with more than 12 classes gets tables but no confusion-matrix chart.
- Tested on Ubuntu with X11 and XWayland. Nothing is Linux-only by design, but Windows and macOS are untested.

## AI use

The application code in this repository was written with Claude Code (Anthropic) under the author's direction. The application does not generate or change results: every number it shows is computed at run time from the model's own outputs and the labels, session logs and reference actions you give it. The coach's default emotion groups and costs were chosen while the code was written and are not taken from a psychology source.

## Credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), used for the model and for inference.
- [Emotion recognition dataset](https://universe.roboflow.com/alaa-haitham/emotion-recognition-rjl9w-ykhyk) on Roboflow Universe, used to train and test the model.
- [Noto Color Emoji](https://github.com/googlefonts/noto-emoji) (Google, SIL Open Font License 1.1), the drawn faces in the screenshots.
