# JointMotionGS

Multi-view 3D Motion Capture Pipeline using **Sapiens** (2D Pose Estimation) and **Depth Anything 3** (Camera Calibration).

## 📁 Project Structure

```
JointMotionGS/
├── scripts/
│   ├── core/                    # Core pipeline scripts
│   │   ├── run_sapiens_batch.py         # Sapiens pose estimation
│   │   ├── restore_original_coordinates.py  # Crop → Original mapping
│   │   ├── run_triangulation_da3.py     # 3D triangulation
│   │   ├── smooth_skeleton_3d.py        # Post-processing
│   │   ├── run_camera_calibration_da3.py # Camera calibration
│   │   └── create_gaps_only.py          # Gap detection
│   ├── visualization/           # Visualization tools
│   │   ├── visualize_skeleton_3d.py
│   │   ├── plot_body_timeseries.py
│   │   ├── plot_occlusion_analysis.py
│   │   ├── create_keypoint_videos.py
│   │   ├── visualize_camera_calibration.py
│   │   └── visualize_camera_layout.py
│   ├── blender/                 # Blender export scripts
│   │   ├── import_skeleton_to_blender.py
│   │   ├── create_humanoid_with_hands.py
│   │   ├── create_humanoid_skeleton.py
│   │   └── create_joints_only.py
│   └── analysis/                # Analysis tools
│       ├── analyze_hands.py
│       ├── extract_gap_frames.py
│       ├── compare_camera_positions.py
│       └── verify_viewing_directions.py
├── data/
│   ├── camera_calibration/      # Camera pose data
│   │   ├── camera_poses.json
│   │   └── camera_poses_real_world.json
│   └── skeleton/                # 3D skeleton outputs (generated)
├── docs/                        # Documentation & reports
│   └── outlier_gap_report.txt
├── README.md
└── .gitignore
```

## 🔄 Pipeline Overview

```
1. Raw Videos (7 synchronized cameras)
        ↓
2. YOLO Detection (Person Crops)
        ↓
3. Sapiens Pose Estimation (308 keypoints)
        ↓
4. Coordinate Restoration (Crop → Original)
        ↓
5. Depth Anything 3 Camera Calibration
        ↓
6. 3D Triangulation (SVD)
        ↓
7. Post-Processing (Gap Detection + Smoothing)
        ↓
8. Blender Export (Animated Skeleton)
```

## 🚀 Quick Start

### Step 1: Sapiens Pose Estimation
```bash
python scripts/core/run_sapiens_batch.py
```

### Step 2: Restore Coordinates
```bash
python scripts/core/restore_original_coordinates.py
```

### Step 3: 3D Triangulation
```bash
python scripts/core/run_triangulation_da3.py
```

### Step 4: Smoothing
```bash
python scripts/core/smooth_skeleton_3d.py
```

### Step 5: Blender Export
```bash
python scripts/blender/create_humanoid_with_hands.py
```

## 📊 Keypoint Structure (Sapiens Goliath - 308 points)

| Range | Count | Description |
|-------|-------|-------------|
| 0-22 | 23 | Body + Feet |
| 23-90 | 68 | Face |
| 91-111 | 21 | Left Hand |
| 112-132 | 21 | Right Hand |
| 133-307 | 175 | Additional detail |

## 📋 Requirements

- Python 3.8+
- OpenCV, NumPy, SciPy, Matplotlib
- [Sapiens](https://github.com/facebookresearch/sapiens)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- Blender 4.0+ (for visualization)

## 📄 License

MIT License
