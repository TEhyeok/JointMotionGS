"""
Restore Sapiens Keypoints to Original Coordinates
Re-runs YOLO to find crop boxes and maps 2D keypoints back to 1080x1920 space.
"""
import cv2
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# Configuration
VIDEO_DIR = Path(r"C:\Users\USER\test1\experiment data\cut_out")
TARGET_SIZE = (768, 1024)  # (width, height)
PADDING_RATIO = 0.2

def restore_coordinates():
    videos = sorted(VIDEO_DIR.glob("device#*_cut.MOV"))
    yolo = YOLO("yolov8m.pt")
    
    print(f"Processing {len(videos)} videos...")
    
    for video_path in videos:
        video_name = video_path.stem
        work_dir = video_path.parent / video_name
        sapiens_dir = work_dir / "sapiens_output_768x1024"
        output_dir = work_dir / "sapiens_original_coords"
        output_dir.mkdir(exist_ok=True)
        
        frames_dir = work_dir / "frames_full"
        frame_files = sorted(frames_dir.glob("*.png"))
        
        print(f"Restoring {video_name} ({len(frame_files)} frames)...")
        
        # We need to process frame by frame to match the crop logic EXACTLY
        for frame_path in tqdm(frame_files):
            json_file = sapiens_dir / (frame_path.stem + ".json")
            if not json_file.exists():
                continue
                
            # 1. Re-calculate Crop (Identical logic to V4 script)
            img = cv2.imread(str(frame_path))
            h, w = img.shape[:2]
            
            results = yolo(img, classes=[0], verbose=False)
            best_box = None
            max_area = 0
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    area = (x2-x1) * (y2-y1)
                    if area > max_area:
                        max_area = area
                        best_box = [x1, y1, x2, y2]
            
            # Default mapping if no person found (should match V4 fallback)
            mapping_scale_x = 1.0
            mapping_scale_y = 1.0
            offset_x = 0
            offset_y = 0
            
            if best_box:
                x1, y1, x2, y2 = best_box
                cx, cy = (x1+x2)/2, (y1+y2)/2
                bw, bh = x2-x1, y2-y1
                
                target_ratio = TARGET_SIZE[1] / TARGET_SIZE[0]
                if bh / bw < target_ratio:
                    new_h = bw * target_ratio
                    new_w = bw
                else:
                    new_w = bh / target_ratio
                    new_h = bh
                
                size_w = new_w * (1 + PADDING_RATIO)
                size_h = new_h * (1 + PADDING_RATIO)
                
                crop_x1 = int(cx - size_w/2)
                crop_y1 = int(cy - size_h/2)
                
                # Sapiens input (768x1024) corresponds to the crop area (size_w x size_h)
                # Formula: Original = (Sapiens / Target_Size) * Crop_Size + Crop_Offset
                mapping_scale_x = size_w / TARGET_SIZE[0]
                mapping_scale_y = size_h / TARGET_SIZE[1]
                offset_x = crop_x1
                offset_y = crop_y1
            
            # 2. Transform Keypoints
            with open(json_file) as f:
                data = json.load(f)
            
            if 'instance_info' in data:
                for inst in data['instance_info']:
                    kpts = np.array(inst['keypoints'])
                    # Apply transform
                    kpts[:, 0] = kpts[:, 0] * mapping_scale_x + offset_x
                    kpts[:, 1] = kpts[:, 1] * mapping_scale_y + offset_y
                    inst['keypoints'] = kpts.tolist()
            
            # Save converted JSON
            with open(output_dir / json_file.name, 'w') as f:
                json.dump(data, f, indent=4)

if __name__ == "__main__":
    restore_coordinates()
