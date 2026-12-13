# Warehouse Pallet Vision

[![tests](https://github.com/afzalbek97/warehouse-pallet-vision/actions/workflows/tests.yml/badge.svg)](https://github.com/afzalbek97/warehouse-pallet-vision/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![YOLO11](https://img.shields.io/badge/detector-YOLO11-purple)
![TensorRT](https://img.shields.io/badge/edge-TensorRT%20%7C%20Jetson-76b900)

Real-time computer vision for a production warehouse. Cameras at a conveyor
and at two freight elevators detect every pallet that enters or leaves,
count it by direction, read the product label on it, and report
**direction + product + quantity** to the inventory backend.

The models are only part of the work. Most of the engineering is in the
system around them:
- tracking objects through forklift occlusion;
- pairing two unsynchronised camera streams;
- turning noisy OCR into a catalogue decision you can trust;
- failing safely: an unreadable label is flagged as *unknown*, never guessed.

<p align="center">
  <img src="docs/media/elevator_demo.gif" width="820" alt="Pallets taken out of two elevators, counted as INPUT">
  <br><sub><b>Elevator, real camera recording.</b> A forklift takes pallets out of the right and left elevators. Each crosses its door's two-line tripwire and raises that door's INPUT count.</sub>
</p>

<p align="center">
  <img src="docs/media/elevator_output_demo.gif" width="720" alt="Pallets loaded into two elevators, counted as OUTPUT">
  <br><sub><b>Elevator, pallets loaded (OUTPUT).</b> Time-lapse recording, frame-interpolated from 10 to 30 fps before counting (see <a href="#field-validation">Field validation</a>).</sub>
</p>

<table align="center">
<tr>
<td align="center"><img src="docs/media/conveyor_input_demo.gif" width="340" alt="Pallet placed on the conveyor, counted as INPUT"><br><sub><b>Conveyor INPUT</b>: a forklift sets a pallet on the line.</sub></td>
<td align="center"><img src="docs/media/conveyor_output_demo.gif" width="290" alt="Pallets carried out by the conveyor, counted as OUTPUT"><br><sub><b>Conveyor OUTPUT</b>: pallets ride out through the door.</sub></td>
</tr>
</table>

<sub>All clips: the scene is blurred for client confidentiality. Only the system's own overlay (tripwires, detections, counters) is left sharp. Model weights, raw footage and site configuration are not part of this repository.</sub>

---

## Contents

[My role](#my-role) ·
[Quick start](#quick-start) ·
[Command reference](#command-reference) ·
[How it works](#how-it-works) ·
[Label OCR](#label-ocr) ·
[Field validation](#field-validation) ·
[Engineering highlights](#engineering-highlights) ·
[Repository structure](#repository-structure) ·
[Configuration](#configuration) ·
[Known limitations](#known-limitations)

---

## My role

I joined as **AI / Computer Vision Engineer**. I took over AI development of a
system another engineer had started: pallet tracking, line-crossing, box
counting, label OCR and backend reporting. I took it from prototype to an
on-site deployment.

- **Detection model.** I redesigned the inherited 8-class, pallet-oriented
  model into a 6-class production model. I rebuilt the dataset (16,000+
  images, class balance and small-object work) and introduced
  model-assisted auto-labeling with human review. Over iterations V6 → V11,
  validation reached **95.1% mAP50-95 / 99.3% mAP50** (YOLO11n, 1024 px,
  TensorRT on Jetson). I also wrote an error analysis of where the model
  still fails. → [docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md)
- **Pipeline audit and hardening.** I fixed defects that would have
  corrupted production data:
  - frames processed twice;
  - neighbouring pallets stealing each other's OCR readings;
  - OCR digit repair corrupting units (`380G` → `3806`);
  - boilerplate filters dropping real product names;
  - memory leaks, thread-safety bugs and hard-coded credentials.

  I also added the test suite and CI.
- **Field tuning of the counters.** On real recordings I placed tripwires
  where the detector still sees the pallet, before forklift occlusion. I
  fixed double counts caused by a pallet detected as two classes in one
  frame, and removed false counts caused by forks lifting a load near the
  line. All of this was done without changing the counting algorithm (see
  [Field validation](#field-validation)).
- **Field integration.** Camera installation, conveyor tests, Jetson edge
  setup, and I/O and server issues on site.

<p align="center"><img src="training/v11/results.png" width="720" alt="V11 training curves"></p>

---

## Quick start

Requirements: Python 3.10+, Git. An NVIDIA GPU is recommended, but
everything also runs on CPU, only slower.

**Windows (PowerShell, e.g. the VS Code terminal)**

```powershell
git clone https://github.com/afzalbek97/warehouse-pallet-vision.git
cd warehouse-pallet-vision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS**

```bash
git clone https://github.com/afzalbek97/warehouse-pallet-vision.git
cd warehouse-pallet-vision
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> For GPU inference, install the CUDA build of PyTorch that matches your
> driver from [pytorch.org](https://pytorch.org/get-started/locally/)
> **before** `pip install -r requirements.txt`.

### 1. Live demo in one command (no custom model needed)

```powershell
python run.py demo
```

This opens the webcam and loads the public YOLO11n COCO model (downloaded
automatically). It tracks **people** across two vertical tripwires:
- walk **left → right** and the INPUT counter goes up;
- walk **right → left** and OUTPUT goes up.

The tracker, the tripwire logic, the counters and the on-screen panel are
the same code that counts pallets on site. Only the class being tracked is
different.

```powershell
python run.py demo --source path\to\any_video.mp4    # any video instead of the webcam
python run.py demo --source "rtsp://user:pass@ip/stream"   # an IP camera
```

### 2. Count pallets on your own footage

```powershell
# a) Draw the tripwires once on a frame of the video
#    (click two points per line; r = undo, s = save, q = quit)
python run.py lines --source my_video.mp4 --output config/tripwire_lines.json

# b) Run the counter with your detector
python run.py conveyor --source my_video.mp4 --model weights.pt
```

Elevator (two doors, four lines):

```powershell
python run.py lines    --source elevator.mp4 --count 4 --output config/elevator_lines.json
python run.py elevator --source elevator.mp4 --model weights.pt --lines config/elevator_lines.json --imgsz 1600
```

### 3. Unit tests

```powershell
python run.py test        # or: python -m pytest
```

The tests cover the OCR-to-catalogue matcher and the camera-pairing logic.
They need no GPU, model or camera, and run in CI on every push.

---

## Command reference

Every runnable part goes through one launcher, `run.py`. It behaves the
same in PowerShell, cmd and bash. Run `python run.py <command> -h` to see
all options.

| Command | What it does | Typical use |
|---|---|---|
| `demo` | Webcam/video tripwire demo with a public COCO model | Show the system live in an interview |
| `conveyor` | IN/OUT counting through one doorway (one line pair) | Conveyor or dock door |
| `elevator` | Two doors in one view, four lines, per-door counts | Freight elevators |
| `lines` | Draw tripwires on a frame, save normalised JSON | Set up a new camera |
| `ocr` | Offline label OCR + catalogue matching report | Measure OCR quality on a recording |
| `pipeline` | Full two-camera pipeline: IN/OUT + OCR + matching + reporting | End-to-end run on recordings |
| `test` | Unit tests | CI / sanity check |

The most useful counter options:

| Option | Meaning |
|---|---|
| `--source` | Video file, camera index (`0` = webcam) or `rtsp://` URL |
| `--model` | YOLO weights (`.pt`, or a TensorRT `.engine` on the edge device) |
| `--lines` | Tripwire JSON (default `config/tripwire_lines.json`) |
| `--classes` | Classes to track, e.g. `pallet` or `person,car` |
| `--imgsz` | Inference size. Raise it for wide frames (e.g. `1600` for 5120×1440) |
| `--match-dist` | Max centroid jump in pixels that keeps the same track ID |
| `--agnostic-nms` | One box per object across classes (prevents double counts) |
| `--output out.mp4` | Also save the annotated video |
| `--no-window` | Headless: print counts only (servers, CI) |

When the input is a recorded file, timing comes from the video's own clock.
The same file therefore gives the same counts on a laptop CPU or on a GPU
server, whether it runs in real time or slower.

---

## How it works

```mermaid
flowchart LR
    A[IN/OUT camera<br/>wide view] --> B[YOLO11 detection]
    B --> C[Centroid tracker]
    C --> D[Two-line tripwire<br/>1→2 = INPUT · 2→1 = OUTPUT]
    D -->|pallet event| E[PendingPalletEvents]

    O[OCR camera<br/>tight 4K view] --> P[YOLO label detection]
    P --> Q[EasyOCR on label crops]
    Q -->|timestamped readings| R[OcrResultBuffer]

    E --> S{Pair by time window}
    R --> S
    S --> T[Product matcher<br/>vote · fuzzy · digit-aware]
    T -->|accept| U[Report scan]
    T -->|review / ambiguous / reject| V[Report unknown<br/>for an operator]
```

**Direction from two lines, not one.** Each track records the order in
which its centroid crosses line 1 and line 2. A single line cannot tell
direction; it also counts jitter as a crossing. With two lines, a count
requires a real traversal of the gap between them. Lines are stored
normalised to `[0, 1]`, so one file works at any stream resolution.

**Two cameras, two questions.** One camera cannot do both jobs:

| Camera | Answers | Why it is separate |
|---|---|---|
| IN/OUT (wide) | *When* did a pallet cross, and *which way*? | Needs the whole doorway in view |
| OCR (tight, 4K) | *Which product* is on it? | Needs pixel density on the label |

Zooming in far enough to read a label loses the clean entry/exit view, and
widening the view loses the resolution OCR needs. Design notes and the
decision log are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Label OCR

The OCR stage reads the label on each pallet and resolves it to one item
of a closed product catalogue (~130 items):

1. **Find the label.** The detector localises label regions (classes such
   as `A_label` and `q_label_A4`), so OCR reads a tight crop instead of the
   whole frame.
2. **Read it.** Each crop is upscaled and read by EasyOCR (Korean +
   English). An optional red-channel + CLAHE pre-processing step handles
   black print on brown cardboard.
3. **Decide.** [`product_matcher.py`](pipeline/product_matcher.py) votes
   across several frames of the same pallet and fuzzy-matches the result
   against the catalogue. Digit mismatches (`180g` vs `380g`) are penalised
   hard. The output is one of four verdicts; only `accept` is written to
   inventory automatically.

Measured on a site recording from the OCR camera:
- the label detector found labels on every pallet that passed;
- quantities (`…EA`), weights (`…g`), lot codes and product codes were read
  consistently across frames;
- in Korean product names, single characters were sometimes misread.

Those single-character errors are exactly what multi-frame voting and
fuzzy matching are there to absorb. The recording and the catalogue belong
to the site, so no OCR footage is published here.

```powershell
python run.py ocr --source ocr_camera.mp4 --model weights.pt --roi-classes a_label,q_label_a4
```

---

## Field validation

Counts from recordings of the deployed cameras, run with the V11 detector.
Every event was checked against the video by eye.

| Scenario | Footage | Result |
|---|---|---|
| Elevator, pallets taken out | Real camera, 5120×1440, 116 s | **4 / 4** counted (right 1, left 3), 0 false |
| Conveyor, pallets out | Phone, 406×720, 60 s | **5** counted, 0 false. All brown-wrapped pallets counted; black-wrapped pallets mostly missed |
| Conveyor, pallet in | Phone, 1280×720, 10 s, time-lapse | **1 / 1** counted, 0 false |
| Elevator, pallets loaded | Phone, 10 fps time-lapse, 20 s | 3 / 8 at native 10 fps → 6 / 8 after interpolating to 30 fps (1 false count) |

What these runs showed, and what was done about it:

- **Tripwire placement matters more than model accuracy.** On the left
  elevator door, the production lines sat just past the point where the
  forklift body hides the pallet, so nothing was ever counted. Moving the
  lines about 6% of the frame width toward the door fixed it, with no code
  change. The conveyor lines were likewise moved upstream, so that counts
  fire about 3.5 s earlier.
- **One pallet, two classes, two counts.** The detector sometimes labels
  the same pallet as two classes in one frame, which creates two tracks.
  Class-agnostic NMS (`--agnostic-nms`) removed these double counts.
- **Frame rate is a hard requirement.** At 10 fps a pallet moves too far
  between frames for a nearest-centroid tracker, so its track is lost
  between the two lines. Live 30 fps streams do not have this problem.
- **Data gap: black stretch-wrapped pallets.** These are under-represented
  in training data. This is the next retraining target.

---

## Engineering highlights

**1. Pairing two cameras by time, not by shared state.**
Both streams run in one process and share one clock. When a tripwire
fires:
- the event waits until the OCR camera has had its chance to see the
  pallet;
- it then collects OCR readings from a time window around the event.

Readings are *consumed* when paired. A pallet with no readable label is
therefore reported as unknown, instead of silently inheriting the previous
pallet's product. When two pallets arrive close together, the window is
split at the midpoint so neither steals the other's label
([ocr_event_bridge.py](pipeline/ocr_event_bridge.py)).

**2. Closed-set matching instead of an LLM.**
With a fixed catalogue, identifying the product is a nearest-neighbour
lookup, not a reasoning task. An LLM would return a *plausible* wrong
product with no sign that it guessed. A wrong product in inventory costs
far more than a flagged unknown. The matcher combines:
- multi-frame voting;
- two-way fuzzy matching;
- digit-aware scoring;
- lot-code and pack-quantity tiebreaks;
- a filter for carton boilerplate (company name, address, phone).

**3. Four verdicts, and "no answer" is a valid answer.**

| Verdict | What happens |
|---|---|
| `accept` | Written to inventory automatically |
| `review`, `ambiguous` | Sent to an operator with the candidate attached |
| `reject` | Nothing is written |

**4. Real-time behaviour under load.**
- One reader thread per camera keeps only the newest frame, so slow
  inference never builds an FFmpeg backlog. The reader reconnects after a
  stream drop.
- Each decoded frame is processed exactly once (frame IDs), so counters
  and recordings are not inflated when the loop outruns the camera.
- Each thread has its own YOLO instance, because Ultralytics and TensorRT
  engines are not thread-safe.
- Display never blocks the workers: frames are dropped, not queued.
- Label drawing on 4K frames does one colour-space round trip per frame
  instead of one per label. In a micro-benchmark with 15 labels this cut
  the time from **567 ms to 37 ms**.

**5. Deterministic replay.**
On recorded input the counters use video time instead of wall-clock time.
A test run is therefore reproducible to the frame, independent of hardware
speed. That property is what made the field tuning above measurable.

---

## Repository structure

```
run.py                     single CLI entry point (demo, counters, tools, tests)
counting/
  conveyor_counter.py      one-doorway IN/OUT counter (tracker + tripwire + panel)
  elevator_counter.py      two-door elevator counter (four lines, per-door counts)
pipeline/
  warehouse_pipeline.py    two-camera pipeline: IN/OUT thread + OCR thread + display
  ocr_event_bridge.py      time-window pairing of pallet events and OCR readings
  product_matcher.py       noisy OCR text -> catalogue item + verdict
  reporting.py             backend client if installed, else console/JSONL reporter
  camera_config.py         camera URLs from environment / .env (never in code)
tools/
  draw_tripwires.py        interactive tripwire editor -> normalised JSON
  ocr_replay_test.py       offline OCR + matching report for a recording
  make_demo_gif.py         privacy-safe demo GIF (blurred scene, sharp overlay)
  split_frames.py          dump frames for annotation
  merge_frames.py          rebuild a video from frames
config/                    *.example.json templates + demo tripwires
tests/                     unit tests (matcher, pairing), run in CI
docs/
  ARCHITECTURE.md          design notes, camera settings, decision log
  MODEL_TRAINING.md        class redesign, dataset, auto-labeling, V6 -> V11
  media/                   demo GIFs
training/v11/              V11 run: hyper-parameters, per-epoch metrics, plots
legacy/                    earlier prototypes kept for history (see its README)
```

---

## Configuration

| File | Purpose | In git |
|---|---|---|
| `.env` | Camera stream URLs, backend URL | No. Copy `.env.example` |
| `config/tripwire_lines.json` | Tripwires for the site camera | No. Create with `run.py lines` |
| `config/products.json` | Product catalogue for the matcher | No. Copy `config/products.example.json` |
| `config/static_text.json` | Carton boilerplate to ignore in OCR | No. Copy the example |
| `config/demo_tripwires.json` | Tripwires used by `run.py demo` | Yes |

Tripwire format (coordinates normalised to the frame):

```json
{"lines": [
  {"order": 1, "points_norm": [[0.45, 0.05], [0.45, 0.95]]},
  {"order": 2, "points_norm": [[0.55, 0.05], [0.55, 0.95]]}
]}
```

Credentials are never stored in code. Camera URLs are read from the
environment or from `.env` through
[`camera_config.py`](pipeline/camera_config.py). Without the production
backend client, reports go to the console and to
`outputs/reports/reports.jsonl`, with a snapshot per event.

---

## Known limitations

- **The tracker is nearest-centroid within a fixed radius.** It is simple
  and deterministic, but it needs about 25 fps or more, and two pallets
  very close together can swap IDs. ByteTrack/Kalman is the next step.
- **Lighting limits OCR on moving pallets.** At 1/60 s a pallet at
  conveyor speed blurs by about 12 px. Stopped pallets read well; external
  lighting is the real fix.
- **Black stretch-wrap** is under-represented in the training data (see
  Field validation).
- **Box counting is off by default.** A fixed quantity of 1 is reported
  until counting is validated on the IN/OUT view.
- **The pairing offset must be measured per site.** The NVR path adds
  latency relative to the direct OCR camera; `OCR_TIME_OFFSET` corrects it.

---

## Tech stack

Python · PyTorch · Ultralytics YOLO11 · TensorRT · NVIDIA Jetson · OpenCV ·
EasyOCR · RapidFuzz · Roboflow · CVAT · FFmpeg · pytest · GitHub Actions

## Author

**Afzalbek Askarov**, AI / Computer Vision Engineer · [github.com/afzalbek97](https://github.com/afzalbek97)
