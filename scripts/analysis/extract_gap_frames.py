"""
Extract Gap Frames from All 7 Camera Videos
Creates a folder with all frames where gaps were detected.
"""
import json
import cv2
import os
from pathlib import Path
from collections import defaultdict

GAP_JSON = Path(r"C:\Users\USER\test1\skeleton_3d_gaps_only.json")
VIDEO_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out")
OUTPUT_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out\gap_frames")

# Camera video mapping
CAMERAS = {
    1: "device#1_cut.MOV",
    2: "device#2_cut.MOV",
    3: "device#3_cut.MOV",
    4: "device#4_cut.MOV",
    5: "device#5_cut.MOV",
    6: "device#6_cut.MOV",
    7: "device#7_cut.MOV",
}

def get_gap_frames():
    """Extract all frame indices with gaps."""
    print(f"Loading {GAP_JSON}...")
    
    with open(GAP_JSON) as f:
        data = json.load(f)
    
    gap_frames = set()
    gap_info = defaultdict(list)  # frame -> list of joint names
    
    JOINT_NAMES = {
        0: "Nose", 5: "L_Shoulder", 6: "R_Shoulder", 7: "L_Elbow", 8: "R_Elbow",
        9: "L_Wrist", 10: "R_Wrist", 11: "L_Hip", 12: "R_Hip",
        13: "L_Knee", 14: "R_Knee", 15: "L_Ankle", 16: "R_Ankle",
        17: "L_BigToe", 18: "L_SmallToe", 19: "L_Heel",
        20: "R_BigToe", 21: "R_SmallToe", 22: "R_Heel",
    }
    
    for frame in data:
        frame_idx = frame['frame_index']
        for joint in frame['joints']:
            if joint.get('is_gap', False):
                gap_frames.add(frame_idx)
                joint_name = JOINT_NAMES.get(joint['id'], f"J{joint['id']}")
                gap_info[frame_idx].append(joint_name)
    
    print(f"  Found {len(gap_frames)} frames with gaps")
    return sorted(gap_frames), gap_info

def extract_frames(gap_frames, gap_info):
    """Extract gap frames from all 7 cameras."""
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\nExtracting frames to {OUTPUT_DIR}...")
    
    for cam_id, video_name in CAMERAS.items():
        video_path = VIDEO_DIR / video_name
        
        if not video_path.exists():
            print(f"  [SKIP] {video_name} not found")
            continue
        
        print(f"  Processing {video_name}...")
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"  [ERROR] Cannot open {video_name}")
            continue
        
        for frame_idx in gap_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                # Create frame folder
                frame_folder = OUTPUT_DIR / f"frame_{frame_idx:04d}"
                frame_folder.mkdir(exist_ok=True)
                
                # Save frame
                output_path = frame_folder / f"device{cam_id}.jpg"
                cv2.imwrite(str(output_path), frame)
        
        cap.release()
    
    # Create info file for each frame
    for frame_idx in gap_frames:
        frame_folder = OUTPUT_DIR / f"frame_{frame_idx:04d}"
        info_path = frame_folder / "gap_info.txt"
        
        with open(info_path, 'w') as f:
            f.write(f"Frame: {frame_idx}\n")
            f.write(f"Joints with gaps:\n")
            for joint_name in gap_info[frame_idx]:
                f.write(f"  - {joint_name}\n")
    
    print(f"\nDone! Extracted {len(gap_frames)} frame sets (7 cameras each)")

def main():
    print("=" * 60)
    print("Extract Gap Frame Images")
    print("=" * 60)
    
    gap_frames, gap_info = get_gap_frames()
    extract_frames(gap_frames, gap_info)
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
