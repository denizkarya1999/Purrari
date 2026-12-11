# CLAUDE.md

Guidance for Claude Code when working in this repository. The README is the full reference
for what the application does and how its numbers are computed. This file covers what you
need to run, test and change the code safely.

## What this is

Purrari is a Python desktop application (Tkinter, Python 3.10 or later) that shows and
measures what a YOLO26m face-emotion detector does: on a webcam, on images and videos, and on
a labeled test set. On top of the detector it runs an interaction coach that compares
uniform-cost search with an if-then baseline. It is the results-and-evaluation tool of a
course project, so its job is to produce numbers that can be explained and repeated.

## Commands

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./Run_Purrari.sh                                          # run; uses .venv when there is one
.venv/bin/python main.py --weights models/yolo26m_emotion_best.pt --camera 0
.venv/bin/python -m unittest discover -s tests -t .      # all tests
.venv/bin/python -m unittest tests.test_planner          # one test module
```

- The tests use `unittest`, not pytest. They run in a few seconds.
- Without a `.venv`, use `python3` in place of `.venv/bin/python`.
- Tkinter is a system package: `sudo apt install python3-tk`.
- `--camera` also takes a video file, which is how the window is tried without a webcam.

## Where things are

- `main.py`: the entry point and its command-line options.
- `purrari/config.py`: paths, the version, the About lines and every default threshold.
- `purrari/detector.py`, `evaluation.py`, `planner.py`, `session.py`, `coach_log.py`,
  `comparison.py`, `smoothing.py`: the logic. None of them imports Tkinter, which is what
  lets the tests run them without the window. Keep it that way.
- `purrari/app.py`, `purrari/theme.py` and `purrari/ui/` (one file per tab): the window.
- `tests/`: unit tests for the evaluation, the planner, the session, the session log, the
  comparison, the averaging over time and the choice of what runs the model.
- `models/`, `outputs/`, `datasets/`: weights, saved results and data. All three are ignored
  by git, except `models/README.md` and `outputs/.gitkeep`.

The README's "Project layout" section describes every module in one line.

## Things to know before changing code

- **The evaluation's matching rule is fixed.** It is the rule of the Ultralytics confusion
  matrix, and a unit test checks that Purrari gives the identical matrix. The numbers still
  differ from `model.val()` on purpose; the README's "How the numbers are computed" section
  says why. If a default in `config.py` changes (confidence, IoU, image size), the README's
  numbers have to be measured again.
- **The session log is a file format.** `coach_log.py` writes the log and reads it back, and
  the Action comparison tab depends on it. A test checks that a log reads back exactly as it
  was written. Change the writer and the reader together.
- **The application never makes up a result.** Every number on screen is computed at run time
  from the model's outputs and the labels or logs it is given. Do not add example or
  placeholder values to results.
- **The coach's defaults are placeholders**, not taken from a psychology source. Do not
  describe them as validated.
- **Model weights.** `.pt` files are pickles and are never committed. Load only trusted ones.
- **On an ARM CPU the model runs as an ONNX export.** `detector.py` exports `.pt` weights once,
  with a free input shape, and keeps the file in `outputs/.cache/` under a name that carries a
  hash of the weights. The export must see the same pixels as PyTorch, so do not make it a
  fixed-shape or quantized one without measuring the results again. `onnx` and `onnxruntime`
  are needed only there; keep them out of the imports at the top of a file. Saved reports name
  what ran the model.
- **Colors.** The window is dark; charts saved with a report are light. Both sets are in
  `theme.py`. Every colored mark also carries its name.
- **Screenshots** show drawn emoji faces, never photos of people.
- Keep `outputs/.gitkeep` tracked. Do not commit its deletion.

## Writing style

The README, code comments and commit messages are written in plain, complete sentences.
Commit subjects are in the imperative and sentence case, for example "Add the About tab".
When behavior changes, update the README in the same piece of work: the tab table, "Saved
files", "Project layout" and the list of what the tests cover.
