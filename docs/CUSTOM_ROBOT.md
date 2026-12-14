# Applying LC2++ to Your Own Camera–LiDAR Platform

LC2++ is designed around a simple **range-only** geometric contract: no LiDAR intensity calibration, no textured 3D mesh, and no RGB-colored point cloud are required. Follow this checklist to adapt LC2++ to a custom robot or dataset.

---

## 1. Required Inputs

1. **Camera intrinsics $K \in \mathbb{R}^{3\times 3}$** (for rectified or undistorted images).
2. **Camera–LiDAR extrinsic transform $T_{\text{cam}\leftarrow\text{lidar}} \in SE(3)$**, calibrated to roughly $\le 1^\circ$ rotation and $\le 0.1\text{ m}$ translation.
3. **Database keyframes** with world-frame poses $T_{w,\text{db}}$ and either:
   - **C→L (camera query against LiDAR map):** single-scan LiDAR point clouds (or local submaps) projected into virtual camera views at the database poses, OR
   - **L→C (LiDAR query against camera map):** rectified/undistorted database RGB images at the database poses.
4. **Query sensor frame:** a single RGB image (C→L) or a single LiDAR scan (L→C).

---

## 2. Step-by-Step Integration

### Step 1: Project single-scan LiDAR to metric depth & disparity
Use [`lc2rerun/render.py`](../lc2rerun/render.py) (`render_depth` / `to_disparity_pil`):
- Project 3D LiDAR points $(x,y,z)$ into the camera image plane via $K \cdot T_{\text{cam}\leftarrow\text{lidar}}$ with z-buffering (keep nearest depth per pixel within $[r_{\min}, r_{\max}] = [0.5, 80.0]\text{ m}$).
- Apply **Euclidean Distance Transform (EDT) nearest-neighbor fill** up to radius $r_{\text{fill}}$:
  - **64–128 beam LiDAR** (HDL-64E, OS1-64, Alpha Prime): $r_{\text{fill}} = 15\text{ px}$ (paper default).
  - **Sparser 16–32 beam LiDAR**: start with $r_{\text{fill}} = 20\text{–}25\text{ px}$ to close vertical ring gaps, keeping in mind that larger fill radii blur foreground-background boundaries.
- Convert valid metric depth $D(u,v) > 0.1\text{ m}$ to normalized inverse depth (disparity) clipped at the 99th percentile for retrieval (`224×224` bilinear resize) and dense matching (native resolution).

### Step 2: Choose Zero-Shot vs. LoRA Retrieval
- **Zero-shot (no training needed):** Use frozen DINOv3 ViT-B/16 with **VLAD-tm** (`configs/new_s2_vladtm.yaml`, 64 clusters fitted on database-modality tokens + training/map mean centering). Expect strong zero-shot top-10 recall in structured urban/campus scenes with zero target-domain training.
- **Map-adapted LoRA (recommended for large databases or severe lighting/weather shifts):**
  If your mapping run captured synchronized camera + LiDAR pairs along the map trajectory, train a lightweight **19 MB LoRA adapter** (`r=64, alpha=128`, depth branch only, frozen RGB teacher) for 30 epochs (~5–10 min on one GPU). Even **50–200 synchronized map pairs** recover most of the full-sequence retrieval gain.

### Step 3: Direction-Aware 2D–3D Lifting & P3P-RANSAC
See [`lc2rerun/geometry.py`](../lc2rerun/geometry.py) and [`lc2rerun/pnp.py`](../lc2rerun/pnp.py):
- **C→L:** Query RGB supplies 2D pixels $(u_a, v_a)$; database metric depth lifts matched pixels $(u_b, v_b)$ to 3D points $X_b$. P3P-RANSAC solves $T_{a\leftarrow b} = T_{\text{query}\leftarrow\text{db}}$, and the map-frame pose is $T_{w,\text{query}} = T_{w,\text{db}} \cdot T_{a\leftarrow b}^{-1}$.
- **L→C:** Database RGB supplies 2D pixels $(u_a, v_a)$; **query** metric depth lifts matched pixels $(u_b, v_b)$ to 3D points $X_b$. P3P-RANSAC solves $T_{a\leftarrow b} = T_{\text{db}\leftarrow\text{query}}$, and the map-frame pose is $T_{w,\text{query}} = T_{w,\text{db}} \cdot T_{a\leftarrow b}$.
- Filter depth-bearing matches to $0.1\text{ m} \le D \le 30.0\text{ m}$ before P3P-RANSAC (`cv2.SOLVEPNP_P3P`, 5 px reprojection threshold, 10,000 iterations, confidence 0.999).

### Step 4: Tune Candidate Count $K$ and Acceptance Threshold $\tau$
- **Candidate selection:** Pick the top-$K$ candidate with the **maximum PnP inlier count $\eta$**.
- **Selective acceptance:** Compute $s = \rho \cdot r_{\text{hi}}$, where $\rho = \eta / N_{\text{valid}}$ is the PnP inlier ratio and $r_{\text{hi}}$ is the fraction of dense correspondences with matcher confidence $\ge 0.95$.
- **Operating-point rule of thumb:**
  - **Safety-critical SLAM loop closure / relocalization (zero false positives preferred):** $\tau \in [0.20, 0.30]$ (default $\tau = 0.20$ yields 88–100% precision across KITTI-360, VIVID++, and Boreas).
  - **High-recall offline localization with downstream outlier filtering (e.g., GNC / PCM in pose-graph optimization):** $\tau \in [0.10, 0.15]$.
  - **Compute-constrained platforms:** Start with $K = 5$ (recovers most of the $K=10$ accuracy at half the matching latency).

---

## 3. Writing a New Dataset Adapter

Subclass `DatasetAdapter` in `lc2rerun/datasets/` (use [`lc2rerun/datasets/kitti360.py`](../lc2rerun/datasets/kitti360.py) or [`lc2rerun/datasets/boreas.py`](../lc2rerun/datasets/boreas.py) as templates) and register it in `lc2rerun/datasets/__init__.py`. You only need to implement:
- `sequences(split)` — list of map/query sequence names
- `frame_table(seq)` — timestamps, file paths, and world poses
- `camera_intrinsics(seq)` & `render_depth(frame_ref)` — projection into the camera plane
- `query_db_split(seq)` — query and database `FrameRef` lists
