"""
Analyze Left Hand vs Right Hand Tracking
Check if left hand positions are correct
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

SKELETON_JSON = Path(r"C:\Users\USER\test1\skeleton_3d.json")
OUTPUT_DIR = Path(r"C:\Users\USER\test1")

# Joint indices
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HAND = list(range(91, 112))   # 21 joints
RIGHT_HAND = list(range(112, 133)) # 21 joints

def load_data():
    print(f"Loading {SKELETON_JSON}...")
    with open(SKELETON_JSON) as f:
        data = json.load(f)
    return data

def analyze_hands(data):
    num_frames = len(data)
    
    # Extract positions
    left_wrist_pos = np.full((num_frames, 3), np.nan)
    right_wrist_pos = np.full((num_frames, 3), np.nan)
    left_hand_center = np.full((num_frames, 3), np.nan)
    right_hand_center = np.full((num_frames, 3), np.nan)
    
    for frame_idx, frame in enumerate(data):
        left_hand_pts = []
        right_hand_pts = []
        
        for joint in frame['joints']:
            j_id = joint['id']
            if joint['x'] is not None:
                pos = np.array([joint['x'], joint['y'], joint['z']])
                
                if j_id == LEFT_WRIST:
                    left_wrist_pos[frame_idx] = pos
                elif j_id == RIGHT_WRIST:
                    right_wrist_pos[frame_idx] = pos
                elif j_id in LEFT_HAND:
                    left_hand_pts.append(pos)
                elif j_id in RIGHT_HAND:
                    right_hand_pts.append(pos)
        
        if left_hand_pts:
            left_hand_center[frame_idx] = np.mean(left_hand_pts, axis=0)
        if right_hand_pts:
            right_hand_center[frame_idx] = np.mean(right_hand_pts, axis=0)
    
    return left_wrist_pos, right_wrist_pos, left_hand_center, right_hand_center

def check_hand_wrist_distance(left_wrist, left_hand, right_wrist, right_hand):
    """Check if hand center is close to wrist."""
    print("\n=== Hand-Wrist Distance Analysis ===")
    
    left_dist = np.nanmean(np.linalg.norm(left_hand - left_wrist, axis=1))
    right_dist = np.nanmean(np.linalg.norm(right_hand - right_wrist, axis=1))
    
    print(f"  Left Hand to L_Wrist distance: {left_dist:.4f}m")
    print(f"  Right Hand to R_Wrist distance: {right_dist:.4f}m")
    
    if left_dist > 0.5:
        print("  ⚠️ WARNING: Left hand is far from wrist - tracking may be wrong!")
    if right_dist > 0.5:
        print("  ⚠️ WARNING: Right hand is far from wrist - tracking may be wrong!")
    
    return left_dist, right_dist

def check_hand_swap(left_wrist, left_hand, right_wrist, right_hand):
    """Check if left/right hands might be swapped."""
    print("\n=== Hand Swap Check ===")
    
    # Check if left hand is closer to right wrist (and vice versa)
    left_to_left = np.nanmean(np.linalg.norm(left_hand - left_wrist, axis=1))
    left_to_right = np.nanmean(np.linalg.norm(left_hand - right_wrist, axis=1))
    right_to_left = np.nanmean(np.linalg.norm(right_hand - left_wrist, axis=1))
    right_to_right = np.nanmean(np.linalg.norm(right_hand - right_wrist, axis=1))
    
    print(f"  Left hand to L_Wrist: {left_to_left:.4f}m")
    print(f"  Left hand to R_Wrist: {left_to_right:.4f}m")
    print(f"  Right hand to L_Wrist: {right_to_left:.4f}m")
    print(f"  Right hand to R_Wrist: {right_to_right:.4f}m")
    
    if left_to_right < left_to_left:
        print("  ⚠️ Left hand is closer to RIGHT wrist - HANDS MAY BE SWAPPED!")
    if right_to_left < right_to_right:
        print("  ⚠️ Right hand is closer to LEFT wrist - HANDS MAY BE SWAPPED!")

def plot_comparison(left_wrist, right_wrist, left_hand, right_hand):
    """Create comparison plots."""
    print("\nGenerating plots...")
    
    frames = np.arange(len(left_wrist))
    
    fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharex=True)
    
    for row, (axis_idx, axis_name) in enumerate(zip([0, 1, 2], ['X', 'Y', 'Z'])):
        # Left side
        ax_left = axes[row, 0]
        ax_left.plot(frames, left_wrist[:, axis_idx], 'b-', label='L_Wrist', linewidth=1)
        ax_left.plot(frames, left_hand[:, axis_idx], 'r--', label='Left Hand Center', linewidth=1)
        ax_left.set_ylabel(f"{axis_name} (m)")
        ax_left.set_title(f"Left Hand - {axis_name}")
        ax_left.legend(loc='upper right')
        ax_left.grid(True, alpha=0.3)
        
        # Right side
        ax_right = axes[row, 1]
        ax_right.plot(frames, right_wrist[:, axis_idx], 'b-', label='R_Wrist', linewidth=1)
        ax_right.plot(frames, right_hand[:, axis_idx], 'g--', label='Right Hand Center', linewidth=1)
        ax_right.set_ylabel(f"{axis_name} (m)")
        ax_right.set_title(f"Right Hand - {axis_name}")
        ax_right.legend(loc='upper right')
        ax_right.grid(True, alpha=0.3)
    
    axes[-1, 0].set_xlabel("Frame")
    axes[-1, 1].set_xlabel("Frame")
    
    plt.suptitle("Hand Tracking Analysis: Wrist vs Hand Center Position", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hand_tracking_analysis.png", dpi=150)
    print(f"  Saved: hand_tracking_analysis.png")

def main():
    print("=" * 60)
    print("Left Hand Tracking Analysis")
    print("=" * 60)
    
    data = load_data()
    
    left_wrist, right_wrist, left_hand, right_hand = analyze_hands(data)
    
    check_hand_wrist_distance(left_wrist, left_hand, right_wrist, right_hand)
    check_hand_swap(left_wrist, left_hand, right_wrist, right_hand)
    
    plot_comparison(left_wrist, right_wrist, left_hand, right_hand)
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    main()
