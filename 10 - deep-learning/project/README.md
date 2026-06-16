# Project: Learned Feature Matching for Visual Localization

**Train a neural network that detects and describes keypoints in images — replacing hand-crafted descriptors (SIFT, ORB) with learned ones that generalize better across viewpoint and illumination changes.**

This directly extends the VO pipeline from module 4 and connects it to the deep learning tools from this module.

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

Requirements:
- Train for 50 epochs on synthetic pairs (or MegaDepth)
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

### Phase 3: Drop-in Replacement for the Module 4 VO Pipeline
**Goal**: Replace the ORB feature tracker in your module 4 visual odometry pipeline with your learned features. Measure whether VO accuracy improves.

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
| ORB (module 4 result) | | |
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
- [ ] Phase 3: Learned features integrated into module 4 VO; RMSE table with 3 methods
- [ ] Phase 4: ≥ 5 success and ≥ 5 failure cases with qualitative analysis
- [ ] Bonus: Implement homographic adaptation (full SuperPoint training procedure)
- [ ] Bonus: Fine-tune on MegaDepth; measure the domain adaptation gap on HPatches

---

## Key Paper

DeTone, D., Malisiewicz, T., & Rabinovich, A. (2018). **SuperPoint: Self-Supervised Interest Point Detection and Description.** CVPRW. [arXiv:1712.07629](https://arxiv.org/abs/1712.07629)

Read before Phase 1. Your architecture is a simplified SuperPoint — knowing the full paper tells you exactly what to add to close the gap.
