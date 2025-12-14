"""
3D Triangulation using DA3 Camera Poses and Sapiens Keypoints
"""
import json
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# Configuration
SAPIENS_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out\device#1_cut\sapiens_original_coords").parent.parent
CAMERA_POSES_PATH = Path(r"C:\Users\USER\test1\camera_calibration\camera_poses.json")
OUTPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d.json")

ORIGINAL_SIZE = (1080, 1920)  # (width, height)

def load_camera_params():
    with open(CAMERA_POSES_PATH) as f:
        data = json.load(f)
    
    cameras = {}
    for name, cam_data in data['cameras'].items():
        # Intrinsics Scaling
        # DA3 seemingly used a scale where cx~140, cy~252.
        # We map validity to 1080x1920.
        cx_da3 = cam_data['intrinsics']['cx']
        cy_da3 = cam_data['intrinsics']['cy']
        
        # Estimate reference size from principal point (assuming centered)
        # cx = W/2 => W = 2*cx
        w_da3 = cx_da3 * 2
        h_da3 = cy_da3 * 2
        
        scale_x = ORIGINAL_SIZE[0] / w_da3
        scale_y = ORIGINAL_SIZE[1] / h_da3
        
        K = np.array([
            [cam_data['intrinsics']['fx'] * scale_x, 0, cam_data['intrinsics']['cx'] * scale_x],
            [0, cam_data['intrinsics']['fy'] * scale_y, cam_data['intrinsics']['cy'] * scale_y],
            [0, 0, 1]
        ])
        
        # Extrinsics
        # P = K [R | t]
        R = np.array(cam_data['rotation_matrix'])
        t = np.array(cam_data['translation']).reshape(3, 1)
        
        # Construct Projection Matrix (3x4)
        Rt = np.hstack((R, t))
        P = K @ Rt
        
        cameras[name] = P
        
    return cameras

def triangulate_point(projections, points):
    """
    Triangulate a single 3D point using SVD.
    projections: list of 3x4 projection matrices
    points: list of (u, v) coordinates
    """
    num_views = len(projections)
    A = np.zeros((num_views * 2, 4))
    
    for i in range(num_views):
        P = projections[i]
        u, v = points[i]
        
        A[2*i] = u * P[2] - P[0]
        A[2*i+1] = v * P[2] - P[1]
        
    U, S, Vt = np.linalg.svd(A)
    X = Vt[-1]
    X = X / X[3]  # Homogeneous to Cartesian
    return X[:3]

def main():
    cameras = load_camera_params()
    camera_names = sorted(cameras.keys())
    print(f"Loaded {len(cameras)} cameras: {camera_names}")
    
    # Locate all Sapiens JSONs
    # Structure: experiment data/cut_out/device#X_cut/sapiens_original_coords/frame_XXXXXX.json
    
    # Determine frame count (from device#1)
    sample_dir = SAPIENS_DIR / f"device#1_cut/sapiens_original_coords"
    if not sample_dir.exists():
        print(f"Error: {sample_dir} not found. Run restore_original_coordinates.py first.")
        return
        
    frames = sorted(sample_dir.glob("*.json"))
    num_frames = len(frames)
    print(f"Processing {num_frames} frames...")
    
    skeleton_3d_data = []
    
    for i in tqdm(range(num_frames)):
        frame_idx = i
        frame_name = f"frame_{i:06d}.json"
        
        points_per_joint = {} # key: joint_idx, value: list of (P, (u,v), confidence)
        
        # Collect 2D points from all cameras
        for cam_idx, cam_name in enumerate(camera_names):
            # device names map to cam names?
            # User said: device#1 -> cam01?
            # Let's assume device#N -> cam0N
            # But keys in json are cam01..cam07
            # Mapping: device#1_cut -> cam01
            dev_name = f"device#{int(cam_name[-2:])}_cut"
            json_path = SAPIENS_DIR / dev_name / "sapiens_original_coords" / frame_name
            
            if not json_path.exists():
                continue
                
            with open(json_path) as f:
                data = json.load(f)
                
            if 'instance_info' in data and len(data['instance_info']) > 0:
                # Assume single person (index 0)
                # Or find best person? For now index 0.
                kpts = data['instance_info'][0]['keypoints']
                scores = data['instance_info'][0]['keypoint_scores']
                
                for j_idx, (pt, score) in enumerate(zip(kpts, scores)):
                    if score > 0.3: # Threshold
                        if j_idx not in points_per_joint:
                            points_per_joint[j_idx] = []
                        points_per_joint[j_idx].append((cameras[cam_name], pt[:2], score))
        
        # Triangulate
        frame_result = {"frame_index": i, "joints": []}
        
        # Sapiens 308 keypoints
        for j_idx in range(308):
            if j_idx in points_per_joint and len(points_per_joint[j_idx]) >= 2:
                data_tuples = points_per_joint[j_idx]
                projs = [t[0] for t in data_tuples]
                pts = [t[1] for t in data_tuples]
                confs = [t[2] for t in data_tuples]
                X = triangulate_point(projs, pts)
                frame_result["joints"].append({
                    "id": j_idx,
                    "x": float(X[0]),
                    "y": float(X[1]),
                    "z": float(X[2]),
                    "num_views": len(projs),
                    "avg_confidence": float(np.mean(confs))
                })
            else:
                # Not enough views
                num_available = len(points_per_joint.get(j_idx, []))
                frame_result["joints"].append({
                    "id": j_idx,
                    "x": None, "y": None, "z": None,
                    "num_views": num_available,
                    "avg_confidence": None
                })
        
        skeleton_3d_data.append(frame_result)
        
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(skeleton_3d_data, f, indent=None) # Compact? No, standard indent takes too much space.
        # Or just save.
    print(f"Saved 3D skeleton to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
