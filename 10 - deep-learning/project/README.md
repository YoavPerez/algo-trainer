# Project: Learned Feature Matching for Visual Localization

**Train a neural network that detects and describes keypoints in images — replacing hand-crafted descriptors (SIFT, ORB) with learned ones that generalize better across viewpoint and illumination changes.**

This connects the feature front end of Module 4 to the deep learning tools from this module, and (if you did Track A) plugs straight into your VO pipeline.

### Contract

| | |
|---|---|
| **Training input** | synthetic homographic pairs (`make_synthetic_pair` below) generated from **any image set that is not HPatches** — default: the first 5 000 images of MS-COCO val2017. MegaDepth is an optional bonus. |
| **Evaluation input** | HPatches (all 116 sequences), plus KITTI seq 00 frames 0–1000 for Phase 3. |
| **Output** | `FeatureNet` checkpoint + `detect_and_describe(img) -> (kpts [N,2], desc [N,256])`, the HPatches table, the Phase 3 table, and the failure gallery. |
| **Baselines** | OpenCV ORB and SIFT run through **the same** matching + evaluation script as your network. |
| **Done when** | every Evaluation Checklist item has a measured number. |

---

## What You're Building

A two-stage learned matching pipeline:

```
Image A ──┐
           ├── Detector/Descriptor Network ──→ {keypoints, descriptors}
Image B ──┘                                           │
                                                      ▼
                                              Descriptor Matching
                                                      │
                                                      ▼
                                          Matched correspondences
                                          (feed into E-matrix / PnP)
```

You will train:
1. **A keypoint detector** — a CNN that outputs a heatmap of keypoint locations
2. **A descriptor network** — a CNN that outputs a 256-d descriptor at each keypoint location
3. **A metric learning loss** — so that descriptors of the same 3D point are similar, and different points are far apart

This is a simplified version of SuperPoint (DeTone et al., 2018).

---

## Dataset

**HPatches** (evaluation) — [download here](https://github.com/hpatches/hpatches-dataset) — 116 scenes, each with homography ground truth. Standard benchmark for descriptor matching.

**MegaDepth** (training, recommended) — [download here](https://www.cs.cornell.edu/projects/megadepth/) — real landmark images with SfM-reconstructed depth and known camera poses.

**Synthetic pairs** (minimal quickstart — generates training data on the fly):
```python
import cv2
import numpy as np

def make_synthetic_pair(image, max_angle=30, max_shift=50):
    """Apply a random homography to an image to create a training pair."""
    h, w = image.shape[:2]
    angle = np.random.uniform(-max_angle, max_angle)
    tx    = np.random.uniform(-max_shift, max_shift)
    ty    = np.random.uniform(-max_shift, max_shift)
    scale = np.random.uniform(0.8, 1.2)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    warped = cv2.warpAffine(image, M, (w, h))
    H = np.vstack([M, [0, 0, 1]])
    return warped, H
```

---

## Architecture

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureNet(nn.Module):
    """
    Shared VGG-style encoder + detector head + descriptor head.
    Input:  (B, 1, H, W) grayscale image
    Output: detector_logits (B, 1, H/8, W/8),
            descriptors     (B, 256, H/8, W/8)  L2-normalized
    """
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.detector_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 1, 1),
        )
        self.descriptor_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 1),
        )

    def forward(self, x):
        feat = self.encoder(x)
        det  = self.detector_head(feat)
        desc = F.normalize(self.descriptor_head(feat), dim=1)
        return det, desc
```

---

## Loss Functions

> **Coverage note.** The M10 notebooks teach the CNN encoder (NB05), the training loop (NB04), and BCE-with-logits (NB08) — enough for the detector head. But **metric learning** (learning an embedding where matching descriptors are close), **triplet / margin-ranking loss**, and **hard-negative mining** are *not* taught anywhere in Module 10 — every notebook loss is MSE/BCE/cross-entropy. Likewise **t-SNE** (Phase 4) isn't covered. Treat the descriptor loss below as new material: the idea is a contrastive objective — pull the true correspondence's descriptors together (`pos_dist`) and push the hardest wrong match apart (`neg_dist`, the max-similarity non-match). If this is your first metric-learning loss, read the SuperPoint paper (linked at the end) before Phase 1.

**Detector loss** — weighted binary cross-entropy against projected GT keypoints:
```python
def detector_loss(pred, gt):
    pos_weight = torch.tensor([20.0], device=pred.device)
    return F.binary_cross_entropy_with_logits(pred, gt, pos_weight=pos_weight)
```

**Descriptor loss** — triplet with hard negative mining:
```python
def descriptor_loss(desc_A, desc_B, matches, margin=0.2):
    pos_dist = 1 - (desc_A * desc_B[matches]).sum(dim=1)
    sim      = desc_A @ desc_B.T
    sim.fill_diagonal_(-1)
    neg_dist = 1 - sim.max(dim=1).values
    return F.relu(pos_dist - neg_dist + margin).mean()
```

---

## Project Phases

### Phase 1: Train the Network
**Goal**: Get the detector and descriptor network training stably.

> **Where do the detector's ground-truth keypoints come from?** `detector_loss` needs a
> target heatmap `gt`, and real images don't ship with keypoint labels. Use a bootstrap:
> run a **classical corner detector** (`cv2.goodFeaturesToTrack` or FAST) on the base image
> to get pseudo-GT keypoints, rasterize them into the `H/8 × W/8` target heatmap, and for the
> paired image warp those same points by the known homography `H`. The descriptor's positive
> matches come from the same warp (a point and its `H`-mapped location correspond). This is
> the minimal viable supervision; the full self-supervised recipe (MagicPoint on synthetic
> shapes + homographic adaptation) is the Phase-1 bonus below.
>
> **Compute:** 50 epochs is a GPU-scale job (CUDA/MPS). On CPU, cut to a few epochs on a
> small subset just to prove the loss decreases and the heatmap sharpens — the goal here is a
> working pipeline, not a SOTA model.

Requirements:
- Train for 50 epochs on synthetic pairs (or MegaDepth) — see the compute note above
- Monitor detector loss and descriptor loss separately
- Visualize detected keypoints and descriptor similarity maps at epochs 1, 10, 50

Key questions:
- Does the detector learn to prefer corners and edges? (Visualize the heatmap on held-out images.)
- How sensitive is performance to descriptor dimension? Compare 64, 128, 256.

Deliverables:
- Training loss curves (both heads)
- Keypoint heatmap visualizations at 3 checkpoints on 5 held-out pairs

---

### Phase 2: Evaluate on HPatches
**Goal**: Measure how well your learned descriptors match against SIFT and ORB on a standard benchmark.

Metrics:
- **Matching Score** — fraction of detected keypoints that have a correct match (reprojection error < 3px)
- **Homography accuracy** — fraction of pairs where RANSAC + H gives < 3px mean transfer error

| Method | Matching Score ↑ | Homography Accuracy ↑ |
|---|---|---|
| SIFT | baseline | baseline |
| ORB | | |
| Yours (epoch 10) | | |
| Yours (epoch 50) | | |

Target: your method should achieve ≥ 80% of SIFT's matching score.

---

### Phase 3: Drop-in Replacement in a Real Pose Pipeline
**Goal**: Measure whether your features improve *geometry*, not just matching scores.

- **If you did Track A**: replace the ORB tracker in your VO pipeline (`5/project-vo`) with your learned features and run frames 0–1000 (this is FINAL_ASSESSMENT E-2).
- **If you did not**: use a core-only substitute — on 200 consecutive KITTI frame pairs (k, k+1), estimate relative rotation with your Module 4 NB02 essential-matrix + RANSAC pipeline from each feature type, and report median rotation error vs GT. (E-2 is then graded on this table.)

```python
class LearnedFeatureTracker:
    def __init__(self, model_path, device='cpu'):
        self.model = FeatureNet()
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        self.device = device

    def detect_and_describe(self, img_gray):
        """Returns: keypoints (N, 2), descriptors (N, 256)"""
        with torch.no_grad():
            x = torch.from_numpy(img_gray[None, None]).float() / 255.0
            det, desc = self.model(x.to(self.device))
        # NMS on detector heatmap, sample desc at keypoint locations
        # ... your implementation
        return keypoints, descriptors

    def match(self, desc1, desc2, ratio_threshold=0.8):
        """Lowe's ratio test on cosine similarity."""
        sim = desc1 @ desc2.T
        # ... your implementation
        return matches
```

Compare on KITTI sequence 00:

| Tracker | Trajectory RMSE (m) | Avg. inliers/frame |
|---|---|---|
| ORB | | |
| SIFT | | |
| Learned (yours) | | |

---

### Phase 4: Failure Analysis
- Show 5 image pairs where your network outperforms SIFT (challenging viewpoint, low texture, motion blur)
- Show 5 image pairs where SIFT outperforms your network
- Visualize t-SNE of descriptors colored by scene point identity — are descriptors of the same 3D point clustered?

---

## Evaluation Checklist

- [ ] Phase 1: Detector heatmap responds to corners/edges, not uniform noise, after training
- [ ] Phase 2: Matching score ≥ 80% of SIFT on HPatches
- [ ] Phase 3: Learned features integrated into the VO pipeline (or the two-view substitute); table with ORB / SIFT / yours
- [ ] Phase 4: ≥ 5 success and ≥ 5 failure cases with qualitative analysis
- [ ] Bonus: Implement homographic adaptation (full SuperPoint training procedure)
- [ ] Bonus: Fine-tune on MegaDepth; measure the domain adaptation gap on HPatches

---

## Key Paper

DeTone, D., Malisiewicz, T., & Rabinovich, A. (2018). **SuperPoint: Self-Supervised Interest Point Detection and Description.** CVPRW. [arXiv:1712.07629](https://arxiv.org/abs/1712.07629)

Read before Phase 1. Your architecture is a simplified SuperPoint — knowing the full paper tells you exactly what to add to close the gap.
