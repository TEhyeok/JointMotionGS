"""
Visualize camera calibration results from COLMAP.
Creates interactive 3D visualization and exports camera coordinates.
"""
import struct
import numpy as np
import json
from pathlib import Path

# Check plotly
try:
    import plotly.graph_objects as go
except ImportError:
    import subprocess
    subprocess.run(["pip", "install", "plotly"])
    import plotly.graph_objects as go

# Configuration
COLMAP_SPARSE = Path(r"C:\Users\USER\test1\camera_calibration\colmap\sparse")
OUTPUT_DIR = Path(r"C:\Users\USER\test1\camera_calibration")

def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    """Read and unpack bytes from a binary file."""
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)

def qvec2rotmat(qvec):
    """Convert quaternion to rotation matrix."""
    qvec = qvec / np.linalg.norm(qvec)
    w, x, y, z = qvec
    R = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ])
    return R

def read_cameras_binary(path):
    """Read COLMAP cameras.bin file."""
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(fid, 24, "iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            width = camera_properties[2]
            height = camera_properties[3]
            # Read 4 params (SIMPLE_RADIAL: f, cx, cy, k)
            num_params = 4
            params = read_next_bytes(fid, 8 * num_params, "d" * num_params)
            cameras[camera_id] = {
                'model_id': model_id,
                'width': width,
                'height': height,
                'params': params
            }
    return cameras

def read_images_binary(path):
    """Read COLMAP images.bin file."""
    images = {}
    with open(path, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(fid, 64, "idddddddi")
            image_id = binary_image_properties[0]
            qw, qx, qy, qz = binary_image_properties[1:5]
            tx, ty, tz = binary_image_properties[5:8]
            camera_id = binary_image_properties[8]
            
            # Read image name
            current_char = read_next_bytes(fid, 1, "c")[0]
            image_name = b""
            while current_char != b"\x00":
                image_name += current_char
                current_char = read_next_bytes(fid, 1, "c")[0]
            image_name = image_name.decode("utf-8")
            
            # Read 2D-3D correspondences
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            _ = read_next_bytes(fid, 24 * num_points2D, "ddq" * num_points2D)
            
            # Compute camera center in world coordinates
            qvec = np.array([qw, qx, qy, qz])
            tvec = np.array([tx, ty, tz])
            R = qvec2rotmat(qvec)
            camera_center = -R.T @ tvec
            
            # Extract camera name from filename (e.g., "cam01_frame_00000.jpg" -> "cam01")
            cam_name = image_name.split('_')[0] if '_' in image_name else image_name
            
            images[image_id] = {
                'name': image_name,
                'cam_name': cam_name,
                'qvec': qvec.tolist(),
                'tvec': tvec.tolist(),
                'camera_id': camera_id,
                'camera_center': camera_center.tolist(),
                'rotation_matrix': R.tolist()
            }
    return images

def read_points3D_binary(path):
    """Read COLMAP points3D.bin file."""
    points3D = {}
    with open(path, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            binary_point_properties = read_next_bytes(fid, 43, "QdddBBBd")
            point3D_id = binary_point_properties[0]
            xyz = np.array(binary_point_properties[1:4])
            rgb = np.array(binary_point_properties[4:7])
            error = binary_point_properties[7]
            track_length = read_next_bytes(fid, 8, "Q")[0]
            _ = read_next_bytes(fid, 8 * track_length, "ii" * track_length)
            
            points3D[point3D_id] = {
                'xyz': xyz,
                'rgb': rgb,
                'error': error
            }
    return points3D

def aggregate_camera_poses(images):
    """Aggregate camera poses by camera name (average positions from multiple frames)."""
    camera_poses = {}
    
    for img in images.values():
        cam_name = img['cam_name']
        if cam_name not in camera_poses:
            camera_poses[cam_name] = {
                'positions': [],
                'qvecs': [],
                'tvecs': []
            }
        camera_poses[cam_name]['positions'].append(img['camera_center'])
        camera_poses[cam_name]['qvecs'].append(img['qvec'])
        camera_poses[cam_name]['tvecs'].append(img['tvec'])
    
    # Average positions for each camera
    result = {}
    for cam_name, data in camera_poses.items():
        positions = np.array(data['positions'])
        avg_position = positions.mean(axis=0)
        
        # Use first quaternion as representative orientation
        result[cam_name] = {
            'position': avg_position.tolist(),
            'position_std': positions.std(axis=0).tolist(),
            'quaternion': data['qvecs'][0],  # [w, x, y, z]
            'num_frames': len(data['positions'])
        }
    
    return result

def visualize_cameras(model_path, output_html, output_json):
    """Create interactive 3D visualization and export camera coordinates."""
    
    print("=" * 60)
    print("Camera Calibration Visualization")
    print("=" * 60)
    
    cameras_file = model_path / "cameras.bin"
    images_file = model_path / "images.bin"
    points3D_file = model_path / "points3D.bin"
    
    # Check files exist
    if not all(f.exists() for f in [cameras_file, images_file, points3D_file]):
        print(f"[ERROR] COLMAP model files not found in {model_path}")
        print("        Run run_colmap_cutout.py first!")
        return None
    
    print(f"[INFO] Reading COLMAP model from {model_path}")
    
    cameras = read_cameras_binary(cameras_file)
    images = read_images_binary(images_file)
    points3D = read_points3D_binary(points3D_file)
    
    print(f"[INFO] Loaded {len(cameras)} cameras, {len(images)} images, {len(points3D)} 3D points")
    
    # Aggregate camera poses
    camera_poses = aggregate_camera_poses(images)
    print(f"[INFO] Found {len(camera_poses)} unique camera positions")
    
    # Export camera poses to JSON
    export_data = {
        'cameras': camera_poses,
        'num_3d_points': len(points3D),
        'model_path': str(model_path)
    }
    
    with open(output_json, 'w') as f:
        json.dump(export_data, f, indent=2)
    print(f"[OK] Camera poses exported to {output_json}")
    
    # Create Plotly visualization
    fig = go.Figure()
    
    # Plot 3D points (subsample for speed)
    if points3D:
        points_xyz = np.array([p['xyz'] for p in points3D.values()])
        points_rgb = np.array([p['rgb'] for p in points3D.values()])
        
        # Subsample if too many points
        step = max(1, len(points_xyz) // 5000)
        
        colors = [f'rgb({int(rgb[0])}, {int(rgb[1])}, {int(rgb[2])})' 
                  for rgb in points_rgb[::step]]
        
        fig.add_trace(go.Scatter3d(
            x=points_xyz[::step, 0],
            y=points_xyz[::step, 1],
            z=points_xyz[::step, 2],
            mode='markers',
            marker=dict(size=2, color=colors, opacity=0.6),
            name='3D Points',
            hoverinfo='skip'
        ))
    
    # Plot camera positions
    cam_names = list(camera_poses.keys())
    cam_positions = np.array([camera_poses[c]['position'] for c in cam_names])
    
    # Color cameras by camera number
    colors = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple']
    
    fig.add_trace(go.Scatter3d(
        x=cam_positions[:, 0],
        y=cam_positions[:, 1],
        z=cam_positions[:, 2],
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
    
    # Add viewing direction arrows for each camera
    for i, (cam_name, pose) in enumerate(camera_poses.items()):
        qvec = np.array(pose['quaternion'])
        R = qvec2rotmat(qvec)
        center = np.array(pose['position'])
        
        # Viewing direction (negative z-axis in camera coordinates)
        direction = -R[:, 2] * 0.3  # Scale for visualization
        
        fig.add_trace(go.Scatter3d(
            x=[center[0], center[0] + direction[0]],
            y=[center[1], center[1] + direction[1]],
            z=[center[2], center[2] + direction[2]],
            mode='lines',
            line=dict(color=colors[i % len(colors)], width=4),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    # Layout
    fig.update_layout(
        title={
            'text': 'Camera Calibration Results<br><sub>7 Cameras - Position and Viewing Direction</sub>',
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
    
    # Save HTML
    fig.write_html(str(output_html))
    print(f"[OK] Interactive visualization saved to {output_html}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("CAMERA POSITION SUMMARY")
    print("=" * 60)
    print(f"{'Camera':<10} {'X':>10} {'Y':>10} {'Z':>10} {'Frames':>8}")
    print("-" * 60)
    for cam_name in sorted(camera_poses.keys()):
        pos = camera_poses[cam_name]['position']
        nf = camera_poses[cam_name]['num_frames']
        print(f"{cam_name:<10} {pos[0]:>10.3f} {pos[1]:>10.3f} {pos[2]:>10.3f} {nf:>8}")
    print("=" * 60)
    
    return camera_poses

def main():
    """Main function to run visualization."""
    
    # Find the latest COLMAP model
    model_dirs = list(COLMAP_SPARSE.glob("*/"))
    
    if not model_dirs:
        print(f"[ERROR] No COLMAP models found in {COLMAP_SPARSE}")
        print("        Run run_colmap_cutout.py first!")
        return
    
    # Use first model (usually "0")
    model_path = sorted(model_dirs)[0]
    
    output_html = OUTPUT_DIR / "camera_visualization.html"
    output_json = OUTPUT_DIR / "camera_poses.json"
    
    camera_poses = visualize_cameras(model_path, output_html, output_json)
    
    if camera_poses:
        print(f"\n[DONE] Visualization complete!")
        print(f"       Open {output_html} in a browser to view.")

if __name__ == "__main__":
    main()
