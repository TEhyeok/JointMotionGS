"""
Create Gap-Marked Dataset (No Interpolation)
- Detect outliers based on acceleration
- Mark as gaps (None) - DO NOT interpolate
- Generate graphs showing only joints with gaps
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d.json")
OUTPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d_gaps_only.json")
OUTPUT_DIR = Path(r"C:\Users\USER\test1")

NUM_JOINTS = 308
BODY_HAND_JOINTS = list(range(23)) + list(range(91, 133))  # 65 joints

JOINT_NAMES = {
    0: "Nose", 1: "L_Eye", 2: "R_Eye", 3: "L_Ear", 4: "R_Ear",
    5: "L_Shoulder", 6: "R_Shoulder", 7: "L_Elbow", 8: "R_Elbow",
    9: "L_Wrist", 10: "R_Wrist", 11: "L_Hip", 12: "R_Hip",
    13: "L_Knee", 14: "R_Knee", 15: "L_Ankle", 16: "R_Ankle",
    17: "L_BigToe", 18: "L_SmallToe", 19: "L_Heel",
    20: "R_BigToe", 21: "R_SmallToe", 22: "R_Heel",
    91: "LH_Wrist", 92: "LH_Thumb1", 95: "LH_Thumb4",
    96: "LH_Index1", 99: "LH_Index4",
    100: "LH_Middle1", 103: "LH_Middle4",
    104: "LH_Ring1", 107: "LH_Ring4",
    108: "LH_Pinky1", 111: "LH_Pinky4",
    112: "RH_Wrist", 113: "RH_Thumb1", 116: "RH_Thumb4",
    117: "RH_Index1", 120: "RH_Index4",
    121: "RH_Middle1", 124: "RH_Middle4",
    125: "RH_Ring1", 128: "RH_Ring4",
    129: "RH_Pinky1", 132: "RH_Pinky4",
}

def load_data(filepath):
    with open(filepath) as f:
        data = json.load(f)
    
    num_frames = len(data)
    coords = np.full((num_frames, NUM_JOINTS, 3), np.nan)
    
    for frame_idx, frame in enumerate(data):
        for joint in frame['joints']:
            j_id = joint['id']
            if joint['x'] is not None:
                coords[frame_idx, j_id] = [joint['x'], joint['y'], joint['z']]
    
    return coords, data

def detect_outliers(coords, accel_threshold=0.015):
    """Detect outliers based on acceleration."""
    print(f"Detecting outliers (threshold={accel_threshold})...")
    
    outlier_mask = np.zeros(coords.shape[:2], dtype=bool)
    gap_info = {}  # joint_id -> list of frame indices
    
    for j_id in BODY_HAND_JOINTS:
        gap_frames = []
        
        for axis in range(3):
            signal = coords[:, j_id, axis]
            
            # Skip if too many NaNs
            if np.isnan(signal).sum() > len(signal) * 0.5:
                continue
            
            # Calculate acceleration (2nd derivative)
            velocity = np.diff(signal, n=1)
            acceleration = np.diff(velocity, n=1)
            
            # Find outlier frames
            outlier_frames = np.where(np.abs(acceleration) > accel_threshold)[0] + 1
            
            for frame in outlier_frames:
                if not np.isnan(signal[frame]):
                    outlier_mask[frame, j_id] = True
                    if frame not in gap_frames:
                        gap_frames.append(frame)
        
        if gap_frames:
            gap_info[j_id] = sorted(gap_frames)
    
    print(f"  Total joints with gaps: {len(gap_info)}")
    return outlier_mask, gap_info

def mark_gaps(coords, outlier_mask):
    """Mark outliers as NaN (gaps) - NO interpolation."""
    print("Marking gaps (no interpolation)...")
    
    gapped = coords.copy()
    gapped[outlier_mask] = np.nan
    
    total_gaps = np.sum(outlier_mask)
    print(f"  Total gap points: {total_gaps}")
    
    return gapped

def save_gapped_data(filepath, gapped_coords, original_data):
    """Save data with gaps (None values)."""
    print(f"Saving to {filepath}...")
    
    output_data = []
    for frame_idx, frame in enumerate(original_data):
        frame_data = {"frame_index": frame_idx, "joints": []}
        
        for joint in frame['joints']:
            j_id = joint['id']
            
            if np.isnan(gapped_coords[frame_idx, j_id]).any():
                # This is a gap
                new_joint = {
                    "id": j_id,
                    "x": None, "y": None, "z": None,
                    "is_gap": True
                }
            else:
                new_joint = {
                    "id": j_id,
                    "x": float(gapped_coords[frame_idx, j_id, 0]),
                    "y": float(gapped_coords[frame_idx, j_id, 1]),
                    "z": float(gapped_coords[frame_idx, j_id, 2]),
                    "is_gap": False
                }
            
            frame_data["joints"].append(new_joint)
        
        output_data.append(frame_data)
    
    with open(filepath, 'w') as f:
        json.dump(output_data, f)
    
    print(f"  Saved {len(output_data)} frames")

def plot_joints_with_gaps(coords, gapped_coords, gap_info, output_path):
    """Plot only joints that have gaps."""
    print(f"Plotting joints with gaps...")
    
    joints_to_plot = [j_id for j_id in gap_info.keys() if j_id in JOINT_NAMES]
    
    if not joints_to_plot:
        print("  No named joints with gaps to plot.")
        return
    
    # Limit to top 12 joints with most gaps
    joints_to_plot = sorted(joints_to_plot, key=lambda x: len(gap_info[x]), reverse=True)[:12]
    
    num_joints = len(joints_to_plot)
    fig, axes = plt.subplots(num_joints, 3, figsize=(18, num_joints * 2), sharex=True)
    
    if num_joints == 1:
        axes = axes.reshape(1, -1)
    
    frames = np.arange(len(coords))
    
    for row, j_id in enumerate(joints_to_plot):
        name = JOINT_NAMES.get(j_id, f"Joint_{j_id}")
        gap_count = len(gap_info[j_id])
        
        for col, axis_name in enumerate(['X', 'Y', 'Z']):
            ax = axes[row, col]
            
            # Original data
            original = coords[:, j_id, col]
            gapped = gapped_coords[:, j_id, col]
            
            # Plot original (before gap detection)
            ax.plot(frames, original, 'b-', alpha=0.3, linewidth=0.8, label='Original')
            
            # Plot gapped data
            ax.plot(frames, gapped, 'g-', linewidth=1, label='After Gap Detection')
            
            # Mark gap positions with red X
            gap_frames = gap_info[j_id]
            gap_values = original[gap_frames]
            ax.scatter(gap_frames, gap_values, c='red', marker='x', s=30, zorder=5, label='Gaps')
            
            ax.set_ylabel(f"{name}\n{axis_name}")
            ax.grid(True, alpha=0.3)
            
            if row == 0:
                ax.set_title(f"{axis_name} Coordinate")
            
            if row == 0 and col == 0:
                ax.legend(loc='upper right', fontsize=7)
        
        # Add gap count annotation
        axes[row, 2].annotate(f"{gap_count} gaps", xy=(1.02, 0.5), xycoords='axes fraction',
                               fontsize=9, color='red', va='center')
    
    axes[-1, 1].set_xlabel("Frame")
    
    plt.suptitle("Joints with Detected Gaps (Red X = Gap Positions)", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Saved plot to {output_path}")

def print_gap_summary(gap_info):
    """Print summary of gaps."""
    print("\n" + "=" * 60)
    print("GAP SUMMARY (Body + Hands)")
    print("=" * 60)
    
    # Sort by gap count
    sorted_joints = sorted(gap_info.items(), key=lambda x: len(x[1]), reverse=True)
    
    for j_id, frames in sorted_joints:
        name = JOINT_NAMES.get(j_id, f"Joint_{j_id}")
        print(f"  {name:15s}: {len(frames):4d} gaps  (frames: {frames[:5]}{'...' if len(frames) > 5 else ''})")

def main():
    print("=" * 60)
    print("Gap Detection (No Interpolation)")
    print("=" * 60)
    
    # Load original data
    coords, original_data = load_data(INPUT_FILE)
    print(f"Loaded {len(coords)} frames")
    
    # Detect outliers
    outlier_mask, gap_info = detect_outliers(coords)
    
    # Mark as gaps (no interpolation)
    gapped_coords = mark_gaps(coords, outlier_mask)
    
    # Save
    save_gapped_data(OUTPUT_FILE, gapped_coords, original_data)
    
    # Print summary
    print_gap_summary(gap_info)
    
    # Plot
    plot_joints_with_gaps(coords, gapped_coords, gap_info, OUTPUT_DIR / "gap_detection_graph.png")
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    main()
