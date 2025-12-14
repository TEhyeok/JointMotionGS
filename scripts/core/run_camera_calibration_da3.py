"""
Camera Calibration using Depth Anything 3

Uses DA3 to:
1. Estimate camera poses from synchronized multi-view video frames
2. Generate depth maps for each camera
3. Visualize camera positions in 3D
4. Export camera coordinates to JSON
"""
import torch
import numpy as np
import json
import glob
import os
from pathlib import Path
from PIL import Image
import cv2

# Configuration
VIDEO_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out")
OUTPUT_DIR = Path(r"C:\Users\USER\test1\camera_calibration")
FRAME_INDEX = 0  # Use first frame for calibration (all cameras synchronized)

def extract_single_frame(video_path: Path, frame_idx: int = 0) -> np.ndarray:
    """Extract a single frame from video."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"Could not read frame {frame_idx} from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

def save_frame_as_temp(frame: np.ndarray, path: Path):
    """Save frame as temporary image file."""
    Image.fromarray(frame).save(path)

def run_camera_calibration():
    """Run DA3-based camera calibration."""
    
    print("=" * 70)
    print("Depth Anything 3 - Camera Calibration")
    print("=" * 70)
    
    # Create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = OUTPUT_DIR / "frames"
    frames_dir.mkdir(exist_ok=True)
    depth_dir = OUTPUT_DIR / "depth_maps"
    depth_dir.mkdir(exist_ok=True)
    
    # Check CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Using device: {device}")
    
    # Load DA3 model
    print("[INFO] Loading Depth Anything 3 model...")
    from depth_anything_3.api import DepthAnything3
    
    model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
    model = model.to(device=device)
    print("[OK] DA3-Large model loaded!")
    
    # Video files
    video_files = sorted(VIDEO_DIR.glob("device#*_cut.MOV"))
    print(f"\n[INFO] Found {len(video_files)} videos:")
    for v in video_files:
        print(f"  - {v.name}")
    
    # Extract synchronized frames from each camera
    print(f"\n[STEP 1] Extracting frame {FRAME_INDEX} from each camera...")
    frame_paths = []
    
    for i, video_path in enumerate(video_files, 1):
        cam_name = f"cam{i:02d}"
        
        # Extract frame
        frame = extract_single_frame(video_path, FRAME_INDEX)
        
        # Save as temp file for DA3
        frame_path = frames_dir / f"{cam_name}_frame{FRAME_INDEX:05d}.png"
        save_frame_as_temp(frame, frame_path)
        frame_paths.append(str(frame_path))
        
        print(f"  {cam_name}: {frame.shape[1]}x{frame.shape[0]} extracted")
    
    print(f"\n[STEP 2] Running DA3 inference on {len(frame_paths)} images...")
    print("         (This may take a while for camera pose estimation)")
    
    # Run DA3 inference - it will estimate poses for all images together
    prediction = model.inference(frame_paths)
    
    print("[OK] DA3 inference complete!")
    
    # Extract results
    print("\n[STEP 3] Processing results...")
    
    # Depth maps
    depths = prediction.depth  # [N, H, W]
    print(f"  Depth maps shape: {depths.shape}")
    
    # Camera extrinsics (world-to-camera, OpenCV/COLMAP format)
    extrinsics = prediction.extrinsics  # [N, 3, 4]
    print(f"  Extrinsics shape: {extrinsics.shape}")
    
    # Camera intrinsics
    intrinsics = prediction.intrinsics  # [N, 3, 3]
    print(f"  Intrinsics shape: {intrinsics.shape}")
    
    # Confidence maps
    conf = prediction.conf  # [N, H, W]
    print(f"  Confidence shape: {conf.shape}")
    
    # Save depth maps
    print("\n[STEP 4] Saving depth maps...")
    import matplotlib.pyplot as plt
    
    for i in range(len(video_files)):
        cam_name = f"cam{i+1:02d}"
        depth = depths[i]
        
        # Save raw depth as numpy
        np.save(depth_dir / f"{cam_name}_depth.npy", depth)
        
        # Save colored visualization
        plt.figure(figsize=(12, 8))
        plt.imshow(depth, cmap='plasma')
        plt.colorbar(label='Depth')
        plt.title(f'{cam_name} - Depth Map (DA3)')
        plt.axis('off')
        plt.savefig(depth_dir / f"{cam_name}_depth_colored.png", dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"  {cam_name}: depth range [{depth.min():.2f}, {depth.max():.2f}]")
    
    # Extract camera positions from extrinsics
    print("\n[STEP 5] Computing camera positions...")
    camera_poses = {}
    
    for i in range(len(video_files)):
        cam_name = f"cam{i+1:02d}"
        
        # Extrinsic is [3, 4] = [R | t] (world-to-camera)
        ext = extrinsics[i]  # [3, 4]
        R = ext[:, :3]  # [3, 3] rotation
        t = ext[:, 3]   # [3] translation
        
        # Camera center in world coordinates: C = -R^T @ t
        camera_center = -R.T @ t
        
        # Viewing direction (negative z-axis in camera frame)
        viewing_direction = -R.T[:, 2]
        
        # Intrinsics
        K = intrinsics[i]
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        camera_poses[cam_name] = {
            'position': camera_center.tolist(),
            'viewing_direction': viewing_direction.tolist(),
            'rotation_matrix': R.tolist(),
            'translation': t.tolist(),
            'intrinsics': {
                'fx': float(fx),
                'fy': float(fy),
                'cx': float(cx),
                'cy': float(cy)
            }
        }
        
        print(f"  {cam_name}: position = [{camera_center[0]:.3f}, {camera_center[1]:.3f}, {camera_center[2]:.3f}]")
    
    # Save camera poses to JSON
    output_json = OUTPUT_DIR / "camera_poses.json"
    export_data = {
        'model': 'DA3-Large',
        'frame_index': FRAME_INDEX,
        'num_cameras': len(video_files),
        'cameras': camera_poses
    }
    
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n[OK] Camera poses saved to: {output_json}")
    
    # Create visualization
    print("\n[STEP 6] Creating 3D visualization...")
    create_visualization(camera_poses, OUTPUT_DIR / "camera_visualization.html")
    
    print("\n" + "=" * 70)
    print("CALIBRATION COMPLETE!")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  - Camera poses: {output_json}")
    print(f"  - Visualization: {OUTPUT_DIR / 'camera_visualization.html'}")
    print(f"  - Depth maps: {depth_dir}")
    
    return camera_poses

def create_visualization(camera_poses: dict, output_path: Path):
    """Create interactive 3D visualization with Plotly."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  [WARN] Plotly not installed, skipping visualization")
        return
    
    fig = go.Figure()
    
    # Camera colors
    colors = ['red', 'orange', 'gold', 'green', 'cyan', 'blue', 'purple']
    
    # Plot camera positions
    cam_names = list(camera_poses.keys())
    positions = np.array([camera_poses[c]['position'] for c in cam_names])
    
    fig.add_trace(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='markers+text',
        marker=dict(
            size=15,
            color=[colors[i % len(colors)] for i in range(len(cam_names))],
            symbol='diamond',
            line=dict(color='white', width=2)
        ),
        text=cam_names,
        textposition="top center",
        name='Cameras',
        hovertemplate='<b>%{text}</b><br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}<extra></extra>'
    ))
    
    # Add viewing direction arrows
    for i, cam_name in enumerate(cam_names):
        pos = np.array(camera_poses[cam_name]['position'])
        direction = np.array(camera_poses[cam_name]['viewing_direction'])
        
        # Scale arrow for visualization
        arrow_end = pos + direction * 0.3
        
        fig.add_trace(go.Scatter3d(
            x=[pos[0], arrow_end[0]],
            y=[pos[1], arrow_end[1]],
            z=[pos[2], arrow_end[2]],
            mode='lines',
            line=dict(color=colors[i % len(colors)], width=5),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    fig.update_layout(
        title={
            'text': 'Camera Calibration (Depth Anything 3)<br><sub>7 Cameras - Position and Viewing Direction</sub>',
            'x': 0.5
        },
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))
        ),
        width=1400,
        height=900,
        showlegend=True
    )
    
    fig.write_html(str(output_path))
    print(f"  [OK] Visualization saved: {output_path}")

def print_camera_summary(camera_poses: dict):
    """Print summary table of camera positions."""
    print("\n" + "=" * 70)
    print("CAMERA POSITION SUMMARY")
    print("=" * 70)
    print(f"{'Camera':<10} {'X':>12} {'Y':>12} {'Z':>12}")
    print("-" * 70)
    
    for cam_name in sorted(camera_poses.keys()):
        pos = camera_poses[cam_name]['position']
        print(f"{cam_name:<10} {pos[0]:>12.4f} {pos[1]:>12.4f} {pos[2]:>12.4f}")
    
    print("=" * 70)

if __name__ == "__main__":
    camera_poses = run_camera_calibration()
    print_camera_summary(camera_poses)
