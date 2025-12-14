"""
Plot Time Series of Body + Feet Keypoints (0-22)
Shows X, Y, Z coordinates over time for each joint.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d.json")
OUTPUT_DIR = Path(r"C:\Users\USER\test1")

# Keypoint names (COCO-WholeBody style)
BODY_PARTS = {
    0: "Nose", 1: "L_Eye", 2: "R_Eye", 3: "L_Ear", 4: "R_Ear",
    5: "L_Shoulder", 6: "R_Shoulder", 7: "L_Elbow", 8: "R_Elbow",
    9: "L_Wrist", 10: "R_Wrist", 11: "L_Hip", 12: "R_Hip",
    13: "L_Knee", 14: "R_Knee", 15: "L_Ankle", 16: "R_Ankle",
    17: "L_BigToe", 18: "L_SmallToe", 19: "L_Heel",
    20: "R_BigToe", 21: "R_SmallToe", 22: "R_Heel"
}

def main():
    print(f"Loading {INPUT_FILE}...")
    with open(INPUT_FILE) as f:
        data = json.load(f)
    
    num_frames = len(data)
    num_joints = 23  # 0-22
    
    # Initialize arrays
    x = np.full((num_frames, num_joints), np.nan)
    y = np.full((num_frames, num_joints), np.nan)
    z = np.full((num_frames, num_joints), np.nan)
    
    # Extract data
    for frame_idx, frame in enumerate(data):
        for joint in frame['joints']:
            j_id = joint['id']
            if j_id < num_joints:
                if joint['x'] is not None:
                    x[frame_idx, j_id] = joint['x']
                    y[frame_idx, j_id] = joint['y']
                    z[frame_idx, j_id] = joint['z']
    
    frames = np.arange(num_frames)
    
    # Plot each axis
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    
    colors = plt.cm.tab20(np.linspace(0, 1, num_joints))
    
    # X axis
    ax = axes[0]
    for j_id in range(num_joints):
        ax.plot(frames, x[:, j_id], label=BODY_PARTS.get(j_id, f"J{j_id}"), color=colors[j_id], alpha=0.7)
    ax.set_ylabel("X (meters)")
    ax.set_title("X Coordinate Over Time (Body + Feet)")
    ax.legend(loc='upper right', ncol=4, fontsize=6)
    ax.grid(True, alpha=0.3)
    
    # Y axis
    ax = axes[1]
    for j_id in range(num_joints):
        ax.plot(frames, y[:, j_id], label=BODY_PARTS.get(j_id, f"J{j_id}"), color=colors[j_id], alpha=0.7)
    ax.set_ylabel("Y (meters)")
    ax.set_title("Y Coordinate Over Time")
    ax.grid(True, alpha=0.3)
    
    # Z axis
    ax = axes[2]
    for j_id in range(num_joints):
        ax.plot(frames, z[:, j_id], label=BODY_PARTS.get(j_id, f"J{j_id}"), color=colors[j_id], alpha=0.7)
    ax.set_ylabel("Z (meters)")
    ax.set_xlabel("Frame")
    ax.set_title("Z Coordinate Over Time")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / "body_keypoints_timeseries.png"
    plt.savefig(output_path, dpi=150)
    print(f"Saved to {output_path}")
    
    # Also show stats
    print("\n=== Gap Summary (None values per joint) ===")
    for j_id in range(num_joints):
        gaps = np.isnan(x[:, j_id]).sum()
        print(f"  {BODY_PARTS.get(j_id, f'J{j_id}'):12s}: {gaps:4d} gaps ({gaps/num_frames*100:.1f}%)")

if __name__ == "__main__":
    main()
