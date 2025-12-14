"""
Plot Time Series with Occlusion Analysis
Shows X, Y, Z coordinates + num_views + avg_confidence for Body keypoints.
Helps classify outliers as occlusion vs detection errors.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d.json")
OUTPUT_DIR = Path(r"C:\Users\USER\test1")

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
    num_joints = 23
    
    # Initialize arrays
    x = np.full((num_frames, num_joints), np.nan)
    y = np.full((num_frames, num_joints), np.nan)
    z = np.full((num_frames, num_joints), np.nan)
    num_views = np.full((num_frames, num_joints), np.nan)
    avg_conf = np.full((num_frames, num_joints), np.nan)
    
    # Extract data
    for frame_idx, frame in enumerate(data):
        for joint in frame['joints']:
            j_id = joint['id']
            if j_id < num_joints:
                if joint['x'] is not None:
                    x[frame_idx, j_id] = joint['x']
                    y[frame_idx, j_id] = joint['y']
                    z[frame_idx, j_id] = joint['z']
                num_views[frame_idx, j_id] = joint.get('num_views', np.nan)
                if joint.get('avg_confidence') is not None:
                    avg_conf[frame_idx, j_id] = joint['avg_confidence']
    
    frames = np.arange(num_frames)
    
    # ===== Plot 1: Coordinate Timeseries =====
    fig1, axes1 = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    colors = plt.cm.tab20(np.linspace(0, 1, num_joints))
    
    for ax, coord, title in zip(axes1, [x, y, z], ['X', 'Y', 'Z']):
        for j_id in range(num_joints):
            ax.plot(frames, coord[:, j_id], label=BODY_PARTS.get(j_id), color=colors[j_id], alpha=0.7, linewidth=0.8)
        ax.set_ylabel(f"{title} (m)")
        ax.set_title(f"{title} Coordinate Over Time (Body + Feet)")
        ax.grid(True, alpha=0.3)
    axes1[0].legend(loc='upper right', ncol=4, fontsize=6)
    axes1[2].set_xlabel("Frame")
    plt.tight_layout()
    fig1.savefig(OUTPUT_DIR / "body_timeseries_xyz.png", dpi=150)
    print(f"Saved: body_timeseries_xyz.png")
    
    # ===== Plot 2: Num Views Heatmap =====
    fig2, ax2 = plt.subplots(figsize=(16, 6))
    im = ax2.imshow(num_views.T, aspect='auto', cmap='RdYlGn', vmin=2, vmax=7)
    ax2.set_yticks(range(num_joints))
    ax2.set_yticklabels([BODY_PARTS.get(i, f"J{i}") for i in range(num_joints)])
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Joint")
    ax2.set_title("Number of Camera Views per Joint (Green=7 cameras, Red=2 cameras)")
    plt.colorbar(im, ax=ax2, label="Num Views")
    plt.tight_layout()
    fig2.savefig(OUTPUT_DIR / "body_numviews_heatmap.png", dpi=150)
    print(f"Saved: body_numviews_heatmap.png")
    
    # ===== Plot 3: Avg Confidence Heatmap =====
    fig3, ax3 = plt.subplots(figsize=(16, 6))
    im3 = ax3.imshow(avg_conf.T, aspect='auto', cmap='RdYlGn', vmin=0.3, vmax=1.0)
    ax3.set_yticks(range(num_joints))
    ax3.set_yticklabels([BODY_PARTS.get(i, f"J{i}") for i in range(num_joints)])
    ax3.set_xlabel("Frame")
    ax3.set_ylabel("Joint")
    ax3.set_title("Average Confidence per Joint (Green=High confidence, Red=Low)")
    plt.colorbar(im3, ax=ax3, label="Avg Confidence")
    plt.tight_layout()
    fig3.savefig(OUTPUT_DIR / "body_confidence_heatmap.png", dpi=150)
    print(f"Saved: body_confidence_heatmap.png")
    
    # ===== Stats =====
    print("\n=== Low View Count Summary (num_views <= 3) ===")
    for j_id in range(num_joints):
        low_view_frames = np.sum(num_views[:, j_id] <= 3)
        print(f"  {BODY_PARTS.get(j_id, f'J{j_id}'):12s}: {low_view_frames:4d} frames ({low_view_frames/num_frames*100:.1f}%)")

if __name__ == "__main__":
    main()
