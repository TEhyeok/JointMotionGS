"""
Visualize 3D Skeleton (Plotly)
Reads skeleton_3d.json and creates interactive HTML visualization.
"""
import json
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

INPUT_FILE = Path(r"C:\Users\USER\test1\skeleton_3d.json")
OUTPUT_HTML = Path(r"C:\Users\USER\test1\skeleton_3d_viz.html")

# GOLIATH skeleton (133 keypoints)
# Simplified connection for visualization (Subset of connections)
# Using standard body parts for clarity
SKELETON_LINKS = [
    (0, 1), (1, 2), (2, 3), (3, 4), # Face/Head
    (5, 6), (5, 7), (6, 8), (7, 9), # Shoulders
    (5, 11), (6, 12), (11, 13), (12, 14), (13, 15), (14, 16), # Arms
    (11, 12), (11, 23), (12, 24), (23, 24), # Torso box
    (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30) # Legs
]
# Note: Goliath indices might differ from COCO-WholeBody (133). 
# If Sapiens 133 is standard COCO-WholeBody, use that.
# The user's V4 script used a custom GOLIATH_SKELETON_INFO dict.
# I should reuse THAT dict for consistency.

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

def main():
    with open(INPUT_FILE) as f:
        data = json.load(f)
        
    print(f"Loaded {len(data)} frames")
    
    # Visualize first, middle, last frames
    indices = [0, len(data)//2, len(data)-1]
    
    fig = go.Figure()
    
    # Use the middle frame for main visualization
    frame = data[indices[1]]
    joints = frame['joints']
    
    # Extract valid points
    x, y, z = [], [], []
    valid_ids = []
    
    for jt in joints:
        if jt['x'] is not None:
            x.append(jt['x'])
            y.append(jt['y'])
            z.append(jt['z'])
            valid_ids.append(jt['id'])
            
    # Scatter points
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(size=4, color='red'),
        name='Joints'
    ))
    
    # Draw Lines
    for _, info in GOLIATH_SKELETON_INFO.items():
        u, v = info['link']
        
        # Check if both u and v are valid in this frame
        p_u = next((item for item in joints if item["id"] == u), None)
        p_v = next((item for item in joints if item["id"] == v), None)
        
        if p_u and p_v and p_u['x'] is not None and p_v['x'] is not None:
             fig.add_trace(go.Scatter3d(
                x=[p_u['x'], p_v['x']],
                y=[p_u['y'], p_v['y']],
                z=[p_u['z'], p_v['z']],
                mode='lines',
                line=dict(color='blue', width=2),
                showlegend=False
            ))

    fig.update_layout(
        title="3D Skeleton Reconstruction (Frame {})".format(indices[1]),
        scene=dict(
            xaxis_title='X (meters)',
            yaxis_title='Y (meters)',
            zaxis_title='Z (meters)',
            aspectmode='data' # Important to see true proportions
        )
    )
    
    fig.write_html(str(OUTPUT_HTML))
    print(f"Saved visualization to {OUTPUT_HTML}")

if __name__ == "__main__":
    main()
