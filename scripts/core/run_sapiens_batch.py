"""
Sapiens Batch Processor (Run AFTER YOLO cropping)
Run this as a SEPARATE process from YOLO to ensure clean environment.
"""
import cv2
import numpy as np
import json
import subprocess
import shutil
from pathlib import Path
from tqdm import tqdm
import sys
import os

# Configuration
VIDEO_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out")
OUTPUT_VIDEOS_DIR = VIDEO_DIR / "sapiens_skeleton_videos"
TARGET_SIZE = (768, 1024)

# GOLIATH skeleton
GOLIATH_SKELETON_INFO = {
    0: {'link': (13, 11), 'color': [0, 255, 0]},
    1: {'link': (11, 9), 'color': [0, 255, 0]},
    2: {'link': (14, 12), 'color': [255, 128, 0]},
    3: {'link': (12, 10), 'color': [255, 128, 0]},
    4: {'link': (9, 10), 'color': [51, 153, 255]},
    5: {'link': (5, 9), 'color': [51, 153, 255]},
    6: {'link': (6, 10), 'color': [51, 153, 255]},
    7: {'link': (5, 6), 'color': [51, 153, 255]},
    8: {'link': (5, 7), 'color': [0, 255, 0]},
    9: {'link': (6, 8), 'color': [255, 128, 0]},
    10: {'link': (7, 62), 'color': [0, 255, 0]},
    11: {'link': (8, 41), 'color': [255, 128, 0]},
    12: {'link': (1, 2), 'color': [51, 153, 255]},
    13: {'link': (0, 1), 'color': [51, 153, 255]},
    14: {'link': (0, 2), 'color': [51, 153, 255]},
    15: {'link': (1, 3), 'color': [51, 153, 255]},
    16: {'link': (2, 4), 'color': [51, 153, 255]},
    17: {'link': (3, 5), 'color': [51, 153, 255]},
    18: {'link': (4, 6), 'color': [51, 153, 255]},
    19: {'link': (13, 15), 'color': [0, 255, 0]},
    20: {'link': (13, 16), 'color': [0, 255, 0]},
    21: {'link': (13, 17), 'color': [0, 255, 0]},
    22: {'link': (14, 18), 'color': [255, 128, 0]},
    23: {'link': (14, 19), 'color': [255, 128, 0]},
    24: {'link': (14, 20), 'color': [255, 128, 0]},
    25: {'link': (62, 45), 'color': [255, 128, 0]},
    26: {'link': (45, 44), 'color': [255, 128, 0]},
    27: {'link': (44, 43), 'color': [255, 128, 0]},
    28: {'link': (43, 42), 'color': [255, 128, 0]},
    29: {'link': (62, 49), 'color': [255, 153, 255]},
    30: {'link': (49, 48), 'color': [255, 153, 255]},
    31: {'link': (48, 47), 'color': [255, 153, 255]},
    32: {'link': (47, 46), 'color': [255, 153, 255]},
    33: {'link': (62, 53), 'color': [102, 178, 255]},
    34: {'link': (53, 52), 'color': [102, 178, 255]},
    35: {'link': (52, 51), 'color': [102, 178, 255]},
    36: {'link': (51, 50), 'color': [102, 178, 255]},
    37: {'link': (62, 57), 'color': [255, 51, 51]},
    38: {'link': (57, 56), 'color': [255, 51, 51]},
    39: {'link': (56, 55), 'color': [255, 51, 51]},
    40: {'link': (55, 54), 'color': [255, 51, 51]},
    41: {'link': (62, 61), 'color': [0, 255, 0]},
    42: {'link': (61, 60), 'color': [0, 255, 0]},
    43: {'link': (60, 59), 'color': [0, 255, 0]},
    44: {'link': (59, 58), 'color': [0, 255, 0]},
    45: {'link': (41, 24), 'color': [255, 128, 0]},
    46: {'link': (24, 23), 'color': [255, 128, 0]},
    47: {'link': (23, 22), 'color': [255, 128, 0]},
    48: {'link': (22, 21), 'color': [255, 128, 0]},
    49: {'link': (41, 28), 'color': [255, 153, 255]},
    50: {'link': (28, 27), 'color': [255, 153, 255]},
    51: {'link': (27, 26), 'color': [255, 153, 255]},
    52: {'link': (26, 25), 'color': [255, 153, 255]},
    53: {'link': (41, 32), 'color': [102, 178, 255]},
    54: {'link': (32, 31), 'color': [102, 178, 255]},
    55: {'link': (31, 30), 'color': [102, 178, 255]},
    56: {'link': (30, 29), 'color': [102, 178, 255]},
    57: {'link': (41, 36), 'color': [255, 51, 51]},
    58: {'link': (36, 35), 'color': [255, 51, 51]},
    59: {'link': (35, 34), 'color': [255, 51, 51]},
    60: {'link': (34, 33), 'color': [255, 51, 51]},
    61: {'link': (41, 40), 'color': [0, 255, 0]},
    62: {'link': (40, 39), 'color': [0, 255, 0]},
    63: {'link': (39, 38), 'color': [0, 255, 0]},
    64: {'link': (38, 37), 'color': [0, 255, 0]},
}

def get_kpt_color(idx):
    if idx <= 4:
        return [255, 153, 51]
    elif idx in [5, 7, 9, 11, 13, 15, 16, 17]:
        return [0, 255, 0]
    elif idx in [6, 8, 10, 12, 14, 18, 19, 20]:
        return [255, 128, 0]
    elif 21 <= idx <= 41:
        return [255, 128, 0]
    elif 42 <= idx <= 62:
        return [0, 255, 0]
    elif 63 <= idx <= 69:
        return [51, 153, 255]
    else:
        return [255, 255, 255]

def phase2_run_sapiens(video_path):
    video_name = video_path.stem
    work_dir = video_path.parent / video_name
    cropped_dir = work_dir / "frames_cropped_768x1024"
    sapiens_dir = work_dir / "sapiens_output_768x1024"
    
    print(f"\n[Phase 2] Sapiens: {video_name}")
    sapiens_dir.mkdir(exist_ok=True)
    
    # Check if cropped frames exist
    if not cropped_dir.exists() or len(list(cropped_dir.glob("*.png"))) == 0:
        print("  WARN: No cropped frames found. Assuming YOLO step failed or skipped. Skipping.")
        return

    # Check existing outputs
    existing_json = list(sapiens_dir.glob("*.json"))
    cropped_count = len(list(cropped_dir.glob("*.png")))
    
    if len(existing_json) == cropped_count and cropped_count > 0:
        print(f"  Sapiens results already exist ({len(existing_json)}), skipping...")
    else:
        sapiens_script = Path(r"C:\Users\USER\test1\sapiens\lite\demo\vis_pose.py")
        checkpoint = Path(r"C:\Users\USER\test1\sapiens\lite\sapiens_lite_host\torchscript\pose\checkpoints\sapiens_1b_pose\sapiens_1b_goliath_best_goliath_AP_639_torchscript.pt2")
        sapiens_root = Path(r"C:\Users\USER\test1\sapiens")
        
        cmd = [
            sys.executable, str(sapiens_script),
            str(checkpoint),
            "--input", str(cropped_dir),
            "--output-root", str(sapiens_dir),
            "--num_keypoints", "133",
            "--shape", "1024", "768",
            "--batch_size", "16",
            "--fp16"
        ]
        
        sapiens_lite = str(sapiens_root / "lite")
        env = {**os.environ, "PYTHONPATH": f"{sapiens_lite};{sapiens_lite}/demo;{os.environ.get('PYTHONPATH', '')}"}
        
        # Adaptive batch size logic - Start Conservative (4)
        for batch_size in [4, 2, 1]:
            print(f"  Running Sapiens (batch={batch_size})...")
            cmd_batch = list(cmd)
            try:
                idx = cmd_batch.index("--batch_size")
                cmd_batch[idx+1] = str(batch_size)
            except ValueError:
                cmd_batch.extend(["--batch_size", str(batch_size)])
            
            # Use real-time output (no capture)
            result = subprocess.run(cmd_batch, env=env, cwd=str(sapiens_root / "lite/demo"))
            
            if result.returncode == 0:
                print(f"  Success (batch={batch_size})")
                return
            else:
                print(f"  ERROR (batch={batch_size}) failed with return code {result.returncode}")
                # stderr is already printed to console
                if batch_size == 1:
                    print(f"  FAILED to process {video_name}")
                    return

def phase3_render(video_path):
    video_name = video_path.stem
    work_dir = video_path.parent / video_name
    cropped_dir = work_dir / "frames_cropped_768x1024"
    sapiens_dir = work_dir / "sapiens_output_768x1024"
    
    print(f"\n[Phase 3] Rendering: {video_name}")
    
    json_files = sorted(sapiens_dir.glob("*.json"))
    if len(json_files) == 0:
        print("  No JSON files found, skipping...")
        return
        
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    output_video = OUTPUT_VIDEOS_DIR / f"{video_name}_sapiens.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video), fourcc, fps, TARGET_SIZE)
    
    KPT_THR = 0.3
    RADIUS = 5
    THICKNESS = 2
    
    for jf in tqdm(json_files, desc="  Rendering"):
        cropped_path = cropped_dir / (jf.stem + '.png')
        if not cropped_path.exists(): continue
        
        img = cv2.imread(str(cropped_path))
        with open(jf) as f:
            data = json.load(f)
        
        if 'instance_info' in data and len(data['instance_info']) > 0:
            kpts = np.array(data['instance_info'][0]['keypoints'])
            scores = np.array(data['instance_info'][0]['keypoint_scores'])
            
            for sk_id, info in GOLIATH_SKELETON_INFO.items():
                pt1_idx, pt2_idx = info['link']
                color = tuple(info['color'][::-1])
                if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                    if scores[pt1_idx] > KPT_THR and scores[pt2_idx] > KPT_THR:
                        x1, y1 = int(kpts[pt1_idx][0]), int(kpts[pt1_idx][1])
                        x2, y2 = int(kpts[pt2_idx][0]), int(kpts[pt2_idx][1])
                        cv2.line(img, (x1, y1), (x2, y2), color, thickness=THICKNESS)
            
            for i in range(min(70, len(kpts))):
                if scores[i] > KPT_THR:
                    color = tuple(get_kpt_color(i)[::-1])
                    cv2.circle(img, (int(kpts[i][0]), int(kpts[i][1])), RADIUS, color, -1)
        out.write(img)
    
    out.release()
    print(f"  Saved: {output_video}")

def main():
    print("="*60)
    print("Sapiens GOLIATH V5 - Isolated Process")
    print("Run this in a fresh terminal for clean VRAM")
    print("="*60)
    
    OUTPUT_VIDEOS_DIR.mkdir(exist_ok=True)
    videos = sorted(VIDEO_DIR.glob("device#*_cut.MOV"))
    
    # Check device#4 first to see if script runs at all
    # Actually device#4 is done, so it's a safe test case (should skip)
    
    for video in videos:
        phase2_run_sapiens(video)
        
    for video in videos:
        phase3_render(video)
        
    print("\n" + "="*60)
    print("COMPLETE!")
    print("="*60)
    subprocess.run(["explorer", str(OUTPUT_VIDEOS_DIR)])

if __name__ == "__main__":
    main()
