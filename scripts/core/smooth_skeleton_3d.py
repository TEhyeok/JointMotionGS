"""
3D Skeleton Post-Processing Pipeline V2
Improved: Acceleration-based outlier detection + Gap marking + Report
"""
import json
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from pathlib import Path
import matplotlib.pyplot as plt

INPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d.json")
OUTPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d_smoothed.json")
OUTPUT_DIR = Path(r"C:\Users\USER\test1")
GAP_REPORT_FILE = Path(r"C:\Users\USER\test1\outlier_gap_report.txt")

NUM_JOINTS = 308
BODY_JOINT_IDS = list(range(23))  # 0-22: Body + Feet

# Bone connections for constraint
BONE_PAIRS = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 11), (6, 12), (5, 6), (11, 12),
    (0, 5), (0, 6),
]

JOINT_NAMES = {
    0: "Nose", 1: "L_Eye", 2: "R_Eye", 3: "L_Ear", 4: "R_Ear",
    5: "L_Shoulder", 6: "R_Shoulder", 7: "L_Elbow", 8: "R_Elbow",
    9: "L_Wrist", 10: "R_Wrist", 11: "L_Hip", 12: "R_Hip",
    13: "L_Knee", 14: "R_Knee", 15: "L_Ankle", 16: "R_Ankle",
    17: "L_BigToe", 18: "L_SmallToe", 19: "L_Heel",
    20: "R_BigToe", 21: "R_SmallToe", 22: "R_Heel"
}

def load_data(filepath):
    with open(filepath) as f:
        data = json.load(f)
    
    num_frames = len(data)
    coords = np.full((num_frames, NUM_JOINTS, 3), np.nan)
    num_views = np.full((num_frames, NUM_JOINTS), np.nan)
    avg_conf = np.full((num_frames, NUM_JOINTS), np.nan)
    
    for frame_idx, frame in enumerate(data):
        for joint in frame['joints']:
            j_id = joint['id']
            if joint['x'] is not None:
                coords[frame_idx, j_id] = [joint['x'], joint['y'], joint['z']]
            num_views[frame_idx, j_id] = joint.get('num_views', np.nan)
            if joint.get('avg_confidence') is not None:
                avg_conf[frame_idx, j_id] = joint['avg_confidence']
    
    return coords, num_views, avg_conf

def step1_detect_outliers_acceleration(coords, accel_threshold=0.02):
    """
    Detect outliers based on acceleration (second derivative).
    Returns a mask where True = outlier (gap).
    """
    print(f"[Step 1] Detecting outliers (acceleration threshold = {accel_threshold})...")
    
    outlier_mask = np.zeros(coords.shape[:2], dtype=bool)  # (frames, joints)
    gap_report = []
    
    for j_id in range(NUM_JOINTS):
        # Calculate acceleration for each axis
        for axis in range(3):
            signal = coords[:, j_id, axis]
            
            # Calculate second derivative (acceleration)
            velocity = np.diff(signal, n=1)
            acceleration = np.diff(velocity, n=1)
            
            # Find frames where acceleration exceeds threshold
            outlier_frames = np.where(np.abs(acceleration) > accel_threshold)[0] + 1  # +1 for offset
            
            for frame in outlier_frames:
                if not np.isnan(signal[frame]):
                    outlier_mask[frame, j_id] = True
                    joint_name = JOINT_NAMES.get(j_id, f"Joint_{j_id}")
                    axis_name = ['X', 'Y', 'Z'][axis]
                    gap_report.append({
                        'frame': frame,
                        'joint_id': j_id,
                        'joint_name': joint_name,
                        'axis': axis_name,
                        'acceleration': float(acceleration[frame - 1])
                    })
    
    total_outliers = np.sum(outlier_mask)
    print(f"  Detected {total_outliers} outlier points across all joints")
    
    return outlier_mask, gap_report

def step2_mark_gaps(coords, outlier_mask):
    """Mark outlier positions as NaN (gaps)."""
    print("[Step 2] Marking outliers as gaps...")
    
    gapped = coords.copy()
    gapped[outlier_mask] = np.nan
    
    gaps_per_joint = np.sum(outlier_mask, axis=0)
    
    print("  Gap count per body joint:")
    for j_id in BODY_JOINT_IDS:
        if gaps_per_joint[j_id] > 0:
            name = JOINT_NAMES.get(j_id, f"J{j_id}")
            print(f"    {name}: {gaps_per_joint[j_id]} gaps")
    
    return gapped

def step3_interpolate_gaps(coords):
    """Fill gaps using cubic spline interpolation."""
    print("[Step 3] Interpolating gaps...")
    
    filled = coords.copy()
    interpolated_count = 0
    
    for j_id in range(NUM_JOINTS):
        for axis in range(3):
            signal = filled[:, j_id, axis]
            valid_mask = ~np.isnan(signal)
            
            if valid_mask.sum() < 4:  # Need at least 4 points for cubic
                continue
            
            if valid_mask.sum() == len(signal):  # No gaps
                continue
            
            valid_indices = np.where(valid_mask)[0]
            valid_values = signal[valid_mask]
            
            # Cubic spline interpolation
            try:
                interp_func = interp1d(valid_indices, valid_values,
                                       kind='cubic', fill_value='extrapolate',
                                       bounds_error=False)
                filled[:, j_id, axis] = interp_func(np.arange(len(signal)))
                interpolated_count += np.sum(~valid_mask)
            except:
                # Fallback to linear
                interp_func = interp1d(valid_indices, valid_values,
                                       kind='linear', fill_value='extrapolate',
                                       bounds_error=False)
                filled[:, j_id, axis] = interp_func(np.arange(len(signal)))
    
    print(f"  Interpolated {interpolated_count} gap values")
    return filled

def step4_savgol_smooth(coords, window=11, polyorder=3):
    """Apply Savitzky-Golay filter for final smoothing."""
    print(f"[Step 4] Savitzky-Golay filter (window={window}, poly={polyorder})...")
    
    smoothed = coords.copy()
    
    for j_id in range(NUM_JOINTS):
        for axis in range(3):
            signal = coords[:, j_id, axis]
            if np.isnan(signal).any():
                continue
            if len(signal) > window:
                smoothed[:, j_id, axis] = savgol_filter(signal, window, polyorder)
    
    return smoothed

def step5_bone_length_constraint(coords, tolerance=0.1):
    """Enforce consistent bone lengths."""
    print(f"[Step 5] Bone length constraint (tolerance={tolerance*100}%)...")
    
    constrained = coords.copy()
    corrections = 0
    
    bone_lengths = {}
    for parent, child in BONE_PAIRS:
        lengths = []
        for frame in range(len(coords)):
            if not np.isnan(coords[frame, parent]).any() and not np.isnan(coords[frame, child]).any():
                length = np.linalg.norm(coords[frame, child] - coords[frame, parent])
                if length > 0.01:
                    lengths.append(length)
        if lengths:
            bone_lengths[(parent, child)] = np.median(lengths)
    
    for parent, child in BONE_PAIRS:
        if (parent, child) not in bone_lengths:
            continue
        
        ref_length = bone_lengths[(parent, child)]
        
        for frame in range(len(coords)):
            if np.isnan(constrained[frame, parent]).any() or np.isnan(constrained[frame, child]).any():
                continue
            
            current_length = np.linalg.norm(constrained[frame, child] - constrained[frame, parent])
            
            if current_length < 0.01:
                continue
            
            error = abs(current_length - ref_length) / ref_length
            
            if error > tolerance:
                direction = constrained[frame, child] - constrained[frame, parent]
                direction = direction / np.linalg.norm(direction)
                constrained[frame, child] = constrained[frame, parent] + direction * ref_length
                corrections += 1
    
    print(f"  Made {corrections} bone length corrections")
    return constrained

def save_gap_report(gap_report, filepath):
    """Save gap report to file."""
    print(f"Saving gap report to {filepath}...")
    
    with open(filepath, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("OUTLIER GAP REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        # Summary by joint
        joint_counts = {}
        for entry in gap_report:
            j_name = entry['joint_name']
            joint_counts[j_name] = joint_counts.get(j_name, 0) + 1
        
        f.write("Summary by Joint:\n")
        for name, count in sorted(joint_counts.items(), key=lambda x: -x[1]):
            f.write(f"  {name}: {count} outliers\n")
        
        f.write("\n" + "-" * 60 + "\n")
        f.write("Detailed List (first 100 entries):\n\n")
        
        for entry in gap_report[:100]:
            f.write(f"Frame {entry['frame']:4d} | {entry['joint_name']:12s} | "
                    f"Axis {entry['axis']} | Accel: {entry['acceleration']:.4f}\n")
        
        if len(gap_report) > 100:
            f.write(f"\n... and {len(gap_report) - 100} more entries\n")
    
    print(f"  Saved {len(gap_report)} outlier entries")

def save_data(filepath, coords, num_views, avg_conf):
    data = []
    for frame_idx in range(len(coords)):
        frame_data = {"frame_index": frame_idx, "joints": []}
        for j_id in range(NUM_JOINTS):
            joint = {
                "id": j_id,
                "x": float(coords[frame_idx, j_id, 0]) if not np.isnan(coords[frame_idx, j_id, 0]) else None,
                "y": float(coords[frame_idx, j_id, 1]) if not np.isnan(coords[frame_idx, j_id, 1]) else None,
                "z": float(coords[frame_idx, j_id, 2]) if not np.isnan(coords[frame_idx, j_id, 2]) else None,
                "num_views": int(num_views[frame_idx, j_id]) if not np.isnan(num_views[frame_idx, j_id]) else None,
                "avg_confidence": float(avg_conf[frame_idx, j_id]) if not np.isnan(avg_conf[frame_idx, j_id]) else None
            }
            frame_data["joints"].append(joint)
        data.append(frame_data)
    
    with open(filepath, 'w') as f:
        json.dump(data, f)
    print(f"Saved to {filepath}")

def compute_metrics(original, smoothed):
    print("\n=== Validation Metrics ===")
    
    def jitter_score(coords):
        acc = np.diff(coords, n=2, axis=0)
        return np.nanmean(np.abs(acc))
    
    orig_jitter = jitter_score(original[:, BODY_JOINT_IDS, :])
    smooth_jitter = jitter_score(smoothed[:, BODY_JOINT_IDS, :])
    jitter_reduction = (1 - smooth_jitter / orig_jitter) * 100
    
    print(f"  Jitter: {orig_jitter:.4f} -> {smooth_jitter:.4f} ({jitter_reduction:.1f}% reduction)")
    
    return {"jitter_reduction_pct": jitter_reduction}

def plot_comparison(original, smoothed, output_path):
    print("Generating comparison plot...")
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    frames = np.arange(len(original))
    
    joints_to_plot = [9, 10, 15, 16]  # Wrists and Ankles
    colors = plt.cm.Set1(np.linspace(0, 1, len(joints_to_plot)))
    
    for ax, axis_idx, axis_name in zip(axes, [0, 1, 2], ['X', 'Y', 'Z']):
        for j_id, color in zip(joints_to_plot, colors):
            name = JOINT_NAMES.get(j_id, f"J{j_id}")
            ax.plot(frames, original[:, j_id, axis_idx],
                    alpha=0.3, linestyle='--', color=color, label=f'{name} (before)')
            ax.plot(frames, smoothed[:, j_id, axis_idx],
                    alpha=0.9, color=color, label=f'{name} (after)')
        
        ax.set_ylabel(f"{axis_name} (m)")
        ax.set_title(f"{axis_name}: Before vs After (Gap Detection + Smoothing)")
        ax.grid(True, alpha=0.3)
    
    axes[0].legend(loc='upper right', ncol=4, fontsize=7)
    axes[2].set_xlabel("Frame")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved comparison to {output_path}")

def main():
    print("=" * 60)
    print("3D Skeleton Post-Processing Pipeline V2")
    print("=" * 60)
    
    # Load
    original, num_views, avg_conf = load_data(INPUT_FILE)
    print(f"Loaded {len(original)} frames, {NUM_JOINTS} joints")
    
    # Step 1: Detect outliers
    outlier_mask, gap_report = step1_detect_outliers_acceleration(original, accel_threshold=0.015)
    
    # Step 2: Mark gaps
    gapped = step2_mark_gaps(original, outlier_mask)
    
    # Step 3: Interpolate gaps
    interpolated = step3_interpolate_gaps(gapped)
    
    # Step 4: Savgol smoothing
    smoothed = step4_savgol_smooth(interpolated)
    
    # Step 5: Bone length constraint
    final = step5_bone_length_constraint(smoothed)
    
    # Save
    save_data(OUTPUT_FILE, final, num_views, avg_conf)
    save_gap_report(gap_report, GAP_REPORT_FILE)
    
    # Metrics
    compute_metrics(original, final)
    
    # Plot
    plot_comparison(original, final, OUTPUT_DIR / "smoothing_comparison_v2.png")
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    main()
