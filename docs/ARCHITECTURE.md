# Architecture and design notes

Companion to the [README](../README.md): why the system is shaped the way
it is, what was tried and rejected, and what is still open.

---

## 1. Two cameras, two jobs

| | IN/OUT camera | OCR camera |
|---|---|---|
| Hardware | 5 MP, recorded through an NVR | 4K, connected directly |
| View | Wide, overhead, tripwire lines | Tight on the pallet face |
| Answers | WHEN and WHICH WAY | WHICH PRODUCT |

They are deliberately not merged: zooming the OCR camera in far enough to
read a label leaves it unable to see a pallet enter or leave cleanly, and
widening it for direction detection costs the pixel density OCR needs.

Both streams are consumed in **one process on one server**, so they share
one clock. No NTP or clock-skew handling is needed for pairing.

---

## 2. Data flow

```
IN/OUT camera ─► YOLO pallet detect ─► tripwire cross ─► PendingPalletEvents
                                                              │
OCR camera ────► YOLO box detect ────► EasyOCR ─► OcrResultBuffer
                                                              │
                                          resolve() ──────────┘
                                                              │
                                                   Reporter ─► backend
```

### Direction

Each tracked pallet records the order in which it crosses line 1 and
line 2. `[1, 2]` is INPUT, `[2, 1]` is OUTPUT; anything else is ignored.
Lines are stored normalised to `[0, 1]` (`config/tripwire_lines.json`), so
they survive resolution changes.

### Pairing

- The OCR thread appends `(timestamp, [texts])` after every OCR pass.
- A tripwire event is held until `LOOKAHEAD_SECONDS` (+ offset) has passed,
  so the OCR camera has had its chance to read that pallet.
- Readings inside `[t − LOOKBACK, t + LOOKAHEAD]` around the event are
  collected and **marked consumed**: the same text can never be attributed
  to two pallets.
- When another event lies inside that range, the window is **clipped at the
  midpoint** between the two events, so neighbouring pallets do not take
  each other's labels.
- An event with no readings by `PENDING_TIMEOUT_SECONDS` is reported as
  unknown.

`OCR_TIME_OFFSET` corrects for the two camera paths having different
latency (the NVR buffers; the direct feed does not). Measure it on day one:
send one pallet through and compare the `[PALLET EVENT]` timestamp with the
`[OCR]` timestamp of a correct read; repeat 3–4 times. When a window comes
up empty, the bridge logs how far away the nearest readings were — that
number is the offset.

### Matching

See the module docstring of `pipeline/product_matcher.py`. Verdicts:

| Verdict | Meaning | Reported as |
|---|---|---|
| `accept` | High score, clear margin, readings agree | successful scan |
| `review` | Probably right; decision rests on one token OCR may have misread | unknown, `ocr_needs_review`, candidate attached |
| `ambiguous` | Several entries equally plausible | unknown, `ocr_ambiguous` |
| `reject` | Nothing resembles a catalogue entry | unknown, `no_ocr_match` |

Returning nothing is a correct answer, not a failure: a wrong product in
inventory is far more expensive than an operator confirming one.

---

## 3. Camera configuration

Main stream: H.264, 3840×2160, ~12 Mbps, smart codec off. The dataset needs
main-stream quality, so recording stays on the main stream.

**Stream slots are limited.** When they run out, many cameras silently hand
new clients the sub-stream instead of refusing. The pipeline prints the
resolution it receives; anything other than 3840×2160 on the OCR camera
means a downgraded stream. Every extra consumer (recorder, browser live
view, relay) costs a slot.

### Exposure — the unresolved trade-off

A stopped pallet wants a slow shutter, a moving one wants fast, and there is
not enough light for fast.

| Shutter | Stopped | Moving (≈0.3 m/s) |
|---|---|---|
| 1/30 | good | ~25 px blur — destroys text |
| 1/60 | good | ~12 px blur |
| 1/125 | usable | ~6 px blur |
| 1/250 | too dark | ~3 px blur |

At 1/250 the camera falls back to monochrome night mode, which also breaks
the red-channel preprocessing below. **The real fix is external lighting**
(white, ~5000 K, 5000+ lm, mounted 30–45° off-axis to avoid glare on
shrink-wrap). Everything else is mitigation:

- ROI encoding over the conveyor area (concentrates bitrate on the label)
- CBR, High profile, no smoothing
- 10 fps instead of 20 (twice the bits per frame at the same bitrate)
- Moderate noise reduction — high values ghost moving text
- Gain as low as the light allows: noise is incompressible and turns into
  block artefacts

---

## 4. Decisions log

| Rejected | Reason |
|---|---|
| HSV white mask for label detection | Finds nothing printed on brown cardboard |
| `cv2.VideoWriter` for dataset recording | Re-encodes, loses quality, CPU-heavy; use stream copy (`ffmpeg -c copy`) |
| `cap.set(FOURCC / WIDTH / HEIGHT)` on RTSP | V4L2 properties, ignored by network streams |
| An LLM to correct OCR | Closed set is a lookup; an LLM returns a plausible wrong product with no signal it guessed |
| MQTT/HTTP between the two threads | Same process; a shared, locked buffer is simpler and has no failure modes of its own |
| Switching shutter per pallet direction | Camera API writes take ~1 s; the pallet is gone |
| Forcing IR-cut to day mode | Correct in principle; unusable without added lighting |

**Preprocessing:** red channel + CLAHE rather than greyscale. Brown
cardboard is bright in red while black ink stays dark; white labels work in
red too, so one path covers both. Available as `OCR_PREPROCESS_RED_CLAHE`
and `tools/ocr_replay_test.py --preprocess`; off by default until compared
on site footage.

---

## 5. Catalogue quirks the matcher must survive

- **Names differing only in digits** (`180g` / `380g`, `1Cup` / `3Cup`) —
  exactly what OCR misreads. Digit mismatches are penalised heavily, and a
  result is downgraded to `review` when frames disagreed on the deciding
  token.
- **Identical names separable by pack quantity** — resolved from the
  quantity field, but never auto-accepted.
- **Identical names separable only by lot code** (`26-1` / `25-1`).
- **Identical name, quantity and lot** — cannot be separated from an image;
  needs a data fix. `ProductCatalogue.duplicate_report()` lists all three
  groups whenever the catalogue changes.

`config/products.example.json` is a synthetic catalogue containing one of
each case; the unit tests run against it.

---

## 6. Dataset collection

**The duplicate trap.** A pallet stopped for 2 s at 20 fps yields ~40
near-identical frames. Extracted naively, the same image is annotated 40
times and near-duplicates land on both sides of the train/val split, so
validation looks excellent while real performance is poor.

**Split train/val by event, never by frame.** Keep blurred frames (flagged)
in training data — the model must see blur — but skip them at inference
(`MIN_SHARPNESS`), where a wrong read is worse than no read.

---

## 7. Open items

- [ ] Validate exposure with real pallets during working hours
- [ ] Measure conveyor speed (blur figures above assume 0.3 m/s)
- [ ] Measure `OCR_TIME_OFFSET` on site
- [ ] External lighting
- [ ] Enable and validate box counting
- [ ] Replace centroid tracker (ByteTrack / Kalman)
- [ ] Region of interest so forklifts and the doorway do not trigger events
- [ ] Event-clip recorder (rolling buffer, stream copy) for dataset video
- [ ] Tune `MIN_SHARPNESS`
- [ ] Service wrapper (systemd) and retention for saved events
