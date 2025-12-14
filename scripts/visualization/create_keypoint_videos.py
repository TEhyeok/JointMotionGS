"""
Create videos with Sapiens 2D keypoints overlaid
- Shows detected points on each frame
- Gap joints highlighted in RED
- Normal joints in GREEN
"""
import json
import cv2
import numpy as np
from pathlib import Path

VIDEO_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out")
SAPIENS_DIR = VIDEO_DIR
GAP_JSON = Path(r"C:\Users\USER\test1\skeleton_3d_gaps_only.json")
OUTPUT_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out\gap_videos_with_points")

CAMERAS = {
    1: ("device#1_cut.MOV", "device#1_cut/sapiens_original_coords"),
    2: ("device#2_cut.MOV", "device#2_cut/sapiens_original_coords"),
    3: ("device#3_cut.MOV", "device#3_cut/sapiens_original_coords"),
    4: ("device#4_cut.MOV", "device#4_cut/sapiens_original_coords"),
    5: ("device#5_cut.MOV", "device#5_cut/sapiens_original_coords"),
    6: ("device#6_cut.MOV", "device#6_cut/sapiens_original_coords"),
    7: ("device#7_cut.MOV", "device#7_cut/sapiens_original_coords"),
}

# Body + Hand joints to display
DISPLAY_JOINTS = list(range(23)) + list(range(91, 133))  # 65 joints

def load_gap_info():
    """Load which joints are gaps at each frame."""
    print("Loading gap info...")
    with open(GAP_JSON) as f:
        data = json.load(f)
    
    gap_map = {}  # frame_idx -> set of joint IDs with gaps
    for frame in data:
        frame_idx = frame['frame_index']
        gaps = set()
        for joint in frame['joints']:
            if joint.get('is_gap', False):
                gaps.add(joint['id'])
        gap_map[frame_idx] = gaps
    
    return gap_map

def draw_keypoints(image, keypoints, scores, gap_joints):
    """Draw keypoints on image."""
    for j_id in DISPLAY_JOINTS:
        if j_id >= len(keypoints):
            continue
        
        x, y = keypoints[j_id][:2]
        score = scores[j_id] if j_id < len(scores) else 0
        
        if x <= 0 or y <= 0 or score < 0.3:
            continue
        
        x, y = int(x), int(y)
        
        # Check if this joint is a gap (RED) or normal (GREEN)
        if j_id in gap_joints:
            color = (0, 0, 255)  # RED for gap
            radius = 8
        else:
            color = (0, 255, 0)  # GREEN for normal
            radius = 5
        
        cv2.circle(image, (x, y), radius, color, -1)
        cv2.circle(image, (x, y), radius, (255, 255, 255), 1)  # White border
    
    return image

def process_camera(cam_id, video_file, sapiens_folder, gap_map):
    """Process one camera video."""
    video_path = VIDEO_DIR / video_file
    sapiens_path = SAPIENS_DIR / sapiens_folder
    
    if not video_path.exists():
        print(f"  [SKIP] Video not found: {video_path}")
        return
    
    if not sapiens_path.exists():
        print(f"  [SKIP] Sapiens folder not found: {sapiens_path}")
        return
    
    print(f"  Processing {video_file}...")
    
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    output_path = OUTPUT_DIR / f"keypoints_device{cam_id}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Load Sapiens keypoints for this frame
        json_path = sapiens_path / f"frame_{frame_idx:06d}.json"
        
        if json_path.exists():
            with open(json_path) as f:
                sapiens_data = json.load(f)
            
            if 'instance_info' in sapiens_data and len(sapiens_data['instance_info']) > 0:
                keypoints = sapiens_data['instance_info'][0]['keypoints']
                scores = sapiens_data['instance_info'][0]['keypoint_scores']
                
                gap_joints = gap_map.get(frame_idx, set())
                frame = draw_keypoints(frame, keypoints, scores, gap_joints)
        
        # Add frame number
        cv2.putText(frame, f"Frame: {frame_idx}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Add legend
        cv2.circle(frame, (10, 60), 8, (0, 255, 0), -1)
        cv2.putText(frame, "Normal", (25, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.circle(frame, (10, 85), 8, (0, 0, 255), -1)
        cv2.putText(frame, "Gap", (25, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    
    print(f"    Saved: {output_path} ({frame_idx} frames)")

def main():
    print("=" * 60)
    print("Creating Videos with Keypoint Overlay")
    print("=" * 60)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    gap_map = load_gap_info()
    
    for cam_id, (video_file, sapiens_folder) in CAMERAS.items():
        process_camera(cam_id, video_file, sapiens_folder, gap_map)
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
