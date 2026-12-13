# Detection model: class redesign, dataset and training

How the production detector was rebuilt after I took over AI development
on the project: from an inherited 8-class pallet-oriented model to a
6-class model focused on what the production line actually needs.

> Product class names are generalised here for confidentiality. Weights and
> data belong to the site and are not distributed.

---

## 1. Class redesign: 8 → 6 classes

The inherited model was built for pallet logistics:

`Box · Pallet · Label · Forklift · Pallet_bottle · Pallet_blue · Pallet_black · Pallet_green`

Most of those categories (pallet colours, forklift) do not drive any
production decision. The line needs to know **which product** is present and
**where its label is**, so the detector was reorganised around those:

| ID | Class | Purpose |
|---|---|---|
| 0 | Label | Product label (small) |
| 1 | Dummy | Dummy/placeholder object on the line |
| 2 | Beverage bottle | Bottled beverage product |
| 3 | Paper cup | Paper cup product |
| 4 | Dairy product | Dairy product |
| 5 | Label_A4 | A4-format shipping label (large) |

A narrower scope means fewer confusable classes, a more focused dataset,
and annotation effort spent where it changes outcomes.

---

## 2. Dataset engineering

The goal was data **quality and coverage**, not raw image count.

- Collected additional production images; organised and validated them.
- Reviewed annotation consistency across annotators and batches.
- Analysed class distribution and added examples for under-represented
  classes.
- Kept separate train / validation / test splits.
- Grew the dataset to 17,959 images, the set the final V11 model was trained on.

**Scale imbalance.** A4 labels occupy a large part of the frame while
product labels are small objects. Left alone, the model learns the large,
easy class and neglects the small one. Addressed by targeted collection of
small-label examples, class-structure changes, and training at a higher
input resolution (1024).

**Tools.** Roboflow and CVAT for annotation and dataset versioning.

Workflow:

```
collect → organise → annotate → review → validate → train → error analysis
   ↑                                                              │
   └──────────────── collect data for the failure cases ──────────┘
```

---

## 3. Model-assisted auto-labeling

Manual annotation stops scaling at thousands of images. A YOLO-assisted
pre-labeling step proposes boxes; a human reviews every image.

| Parameter | Value | Note |
|---|---:|---|
| Confidence threshold | 0.15 | Low on purpose: a missed box costs more review time than a wrong one is to delete |
| IoU threshold | 0.60 | |
| Image size | 640 | 1024 failed in the labeling tool's pipeline |
| Batch size | 1 | |

| Iteration | Proposed boxes | Images with no proposal |
|---|---:|---:|
| v3 | 2,459 | 65 |
| v4 | 611 | 9 |

These are counts of **generated** proposals, not verified annotation
accuracy. Every proposal was reviewed by hand: unreviewed auto-labels feed
the model's own mistakes back into its training data.

---

## 4. Training iterations

Iterative loop: dataset → train → validate → error analysis → dataset fixes
→ retrain.

| Version | Focus | Data | Result (validation) |
|---|---|---|---|
| V6 | First 6-class model | — | — |
| V9 | Dataset expansion, class structure | 9,531 train / 2,720 val | 83.1% mAP50-95 on the label class |
| V10 | Further expansion, 100 epochs | 10,579 train / 3,014 val / 1,488 test | 93.0% mAP50-95 |
| V11 | Improved dataset, 150 epochs, imgsz 1024 | see below | **95.1% mAP50-95** |

### V11 run

The full configuration is in [training/v11/args.yaml](../training/v11/args.yaml)
(server paths removed). The per-epoch log is in
[training/v11/results.csv](../training/v11/results.csv).

| Parameter | Value |
|---|---|
| Model | YOLO11n (nano), fine-tuned from the V10 best checkpoint |
| Epochs | 150 (patience 30, never triggered) |
| Input size / batch | 1024 / 8 |
| Optimizer | AdamW, lr0 0.001 → lrf 0.01 (linear), 3 warm-up epochs |
| Augmentation | mosaic 0.5 (off for the last 10 epochs), scale 0.3, translate 0.05, HSV, horizontal flip; no vertical flip or rotation, because the cameras are fixed |
| Training time | 3.6 h on an NVIDIA RTX 4090 (24 GB), AMP on |
| Deployment | TensorRT engine |

Final validation metrics at epoch 150, which is also the best epoch:

| Metric | Value |
|---|---:|
| mAP50-95 | **0.951** |
| mAP50 | 0.993 |
| Precision | 0.987 |
| Recall | 0.987 |

Per class, from the PR curve and confusion matrix:

| Class | Val instances | AP50 | Recall (diagonal) |
|---|---:|---:|---:|
| Label | 3,402 | 0.989 | 0.985 |
| Label_A4 | 1,677 | 0.991 | 0.978 |
| Dummy | 1,560 | 0.994 | 0.996 |
| Dairy product | 781 | 0.994 | 0.997 |
| Paper cup | 770 | 0.994 | 0.992 |
| Beverage bottle | 767 | 0.995 | 0.993 |

![V11 training curves](../training/v11/results.png)

![V11 confusion matrix](../training/v11/confusion_matrix.png)

**Error analysis.**
- Cross-class confusion is almost zero. The only notable pair is Label and
  Label_A4, which were confused 14 times; both are paper labels.
- The dominant error is **false positives on background**. 113 of the 211
  background detections are "Label", and 49 are "Label_A4". Printed text on
  the cartons looks like a label. This is why the pipeline does not trust a
  single detection: a Label box only counts once OCR has matched it against
  the product catalogue (see [ARCHITECTURE.md](ARCHITECTURE.md)).
- Missed objects are concentrated in the label classes: 42 Label and 30
  Label_A4 instances were not detected. These are mostly small or
  motion-blurred labels, so they are the next target for data collection.
- mAP50-95 was still rising slowly at epoch 150. mAP50 had plateaued at
  about 0.993 since roughly epoch 80, so the remaining gain is in box
  tightness, not recall.

**How to read 95.1%.** It is a validation-set figure. The images are
frames extracted from conveyor video, so neighbouring frames can be
near-duplicates across the train and val splits, and the score is likely
optimistic. A fair number needs the held-out test split, or footage from a
different day. Production accuracy also depends on lighting, motion blur
and camera placement, and is measured separately on site.

Not published: the weights (client-specific), and the train/val batch
mosaics, because they show client packaging, addresses and phone numbers.

---

## 5. Field integration work

Offline metrics do not surface the problems that stop a deployment. On
site I worked on:

- camera installation and placement on the conveyor,
- conveyor detection tests with GOOD products,
- elevator I/O communication issues,
- NVIDIA Jetson Nano setup for edge inference,
- an EasyOCR inference server,
- disk-exhaustion on an older recording server (unbounded video storage).

---

## 6. Next: print-quality inspection (GOOD / NG / UNKNOWN)

Detecting a product is not the same as checking that what is printed on it
is acceptable. A correctly detected product can carry a defective print.

| Class | Meaning |
|---|---|
| GOOD | Print acceptable |
| NG | Smudged, bleeding, faded, wrong or unreadable print |
| UNKNOWN | Not confident — route to a human |

Planned as a separate stage: detect product → locate print region →
evaluate quality → decide → report. `UNKNOWN` follows the same principle as
the OCR matcher: an uncertain answer is escalated, never guessed. The model
choice (classifier vs. anomaly detection) depends on how many NG samples the
line produces, which is the first thing to measure.
