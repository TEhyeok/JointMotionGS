"""
Visualize camera layout from top-down and 3D views
Shows the semicircular arrangement around the subject
"""
import json
import numpy as np
from pathlib import Path

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    import subprocess
    subprocess.run(["pip", "install", "plotly"])
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

# Load real-world camera poses
with open('camera_calibration/camera_poses_real_world.json') as f:
    data = json.load(f)

cameras = data['cameras']
cam_names = sorted(cameras.keys())
positions = np.array([cameras[c]['position'] for c in cam_names])

# Load original poses for viewing directions
with open('camera_calibration/camera_poses.json') as f:
    orig_data = json.load(f)

viewing_dirs = np.array([orig_data['cameras'][c]['viewing_direction'] for c in cam_names])

# Transform viewing directions to real-world coordinates
transform = np.array([
    [1, 0, 0],
    [0, 0, 1],
    [0, -1, 0]
])
real_viewing_dirs = viewing_dirs @ transform.T

colors = ['#FF4444', '#FF8C00', '#FFD700', '#32CD32', '#00CED1', '#4169E1', '#8A2BE2']

# Create figure with multiple subplots
fig = make_subplots(
    rows=1, cols=2,
    specs=[[{'type': 'xy'}, {'type': 'scene'}]],
    subplot_titles=('Top-Down View (위에서 본 배치)', '3D View'),
    column_widths=[0.5, 0.5]
)

# ========== TOP-DOWN VIEW (Left) ==========
# Camera positions
fig.add_trace(
    go.Scatter(
        x=positions[:, 0],
        y=positions[:, 1],
        mode='markers+text',
        marker=dict(size=20, color=colors, symbol='diamond'),
        text=cam_names,
        textposition='top center',
        name='Cameras',
        hovertemplate='<b>%{text}</b><br>X: %{x:.2f}m<br>Y: %{y:.2f}m<extra></extra>'
    ),
    row=1, col=1
)

# Viewing direction arrows
for i, cam in enumerate(cam_names):
    pos = positions[i]
    vdir = real_viewing_dirs[i]
    
    # Normalize and scale
    vdir_norm = vdir / np.linalg.norm(vdir) * 1.0  # 1m arrow length
    
    fig.add_trace(
        go.Scatter(
            x=[pos[0], pos[0] + vdir_norm[0]],
            y=[pos[1], pos[1] + vdir_norm[1]],
            mode='lines',
            line=dict(color=colors[i], width=4),
            showlegend=False,
            hoverinfo='skip'
        ),
        row=1, col=1
    )
    
    # Arrow head
    fig.add_annotation(
        x=pos[0] + vdir_norm[0],
        y=pos[1] + vdir_norm[1],
        ax=pos[0] + vdir_norm[0] * 0.7,
        ay=pos[1] + vdir_norm[1] * 0.7,
        xref='x', yref='y',
        axref='x', ayref='y',
        showarrow=True,
        arrowhead=2,
        arrowsize=1.5,
        arrowwidth=2,
        arrowcolor=colors[i]
    )

# Subject position (estimated center)
subject_x = 0
subject_y = 3  # Approximate subject position
fig.add_trace(
    go.Scatter(
        x=[subject_x],
        y=[subject_y],
        mode='markers',
        marker=dict(size=30, color='magenta', symbol='circle', 
                   line=dict(color='white', width=2)),
        name='피사체 (추정)',
        hoverinfo='name'
    ),
    row=1, col=1
)

# Draw semicircle reference
theta = np.linspace(-np.pi/3, 4*np.pi/3, 50)
radius = 3.5
circle_x = subject_x + radius * np.cos(theta)
circle_y = subject_y + radius * np.sin(theta)
fig.add_trace(
    go.Scatter(
        x=circle_x,
        y=circle_y,
        mode='lines',
        line=dict(color='gray', width=1, dash='dash'),
        name='반원 가이드',
        showlegend=False,
        hoverinfo='skip'
    ),
    row=1, col=1
)

# ========== 3D VIEW (Right) ==========
# Floor plane
xx, yy = np.meshgrid(np.linspace(-5, 4, 10), np.linspace(-2, 8, 10))
zz = np.zeros_like(xx)

fig.add_trace(
    go.Surface(
        x=xx, y=yy, z=zz,
        opacity=0.3,
        colorscale=[[0, '#90EE90'], [1, '#90EE90']],
        showscale=False,
        name='바닥 (Z=0)',
        hoverinfo='skip'
    ),
    row=1, col=2
)

# Camera positions in 3D
fig.add_trace(
    go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='markers+text',
        marker=dict(size=10, color=colors, symbol='diamond'),
        text=cam_names,
        textposition='top center',
        name='Cameras',
        hovertemplate='<b>%{text}</b><br>X: %{x:.2f}m<br>Y: %{y:.2f}m<br>Z: %{z:.2f}m<extra></extra>'
    ),
    row=1, col=2
)

# Viewing directions in 3D
for i, cam in enumerate(cam_names):
    pos = positions[i]
    vdir = real_viewing_dirs[i]
    vdir_norm = vdir / np.linalg.norm(vdir) * 1.5
    
    fig.add_trace(
        go.Scatter3d(
            x=[pos[0], pos[0] + vdir_norm[0]],
            y=[pos[1], pos[1] + vdir_norm[1]],
            z=[pos[2], pos[2] + vdir_norm[2]],
            mode='lines',
            line=dict(color=colors[i], width=5),
            showlegend=False,
            hoverinfo='skip'
        ),
        row=1, col=2
    )

# Vertical lines from cameras to floor
for i, cam in enumerate(cam_names):
    pos = positions[i]
    fig.add_trace(
        go.Scatter3d(
            x=[pos[0], pos[0]],
            y=[pos[1], pos[1]],
            z=[0, pos[2]],
            mode='lines',
            line=dict(color='gray', width=2, dash='dash'),
            showlegend=False,
            hoverinfo='skip'
        ),
        row=1, col=2
    )

# Subject in 3D
fig.add_trace(
    go.Scatter3d(
        x=[subject_x],
        y=[subject_y],
        z=[0.9],  # Approximate subject waist height
        mode='markers',
        marker=dict(size=15, color='magenta', symbol='circle'),
        name='피사체',
        hoverinfo='name'
    ),
    row=1, col=2
)

# Subject body approximation (cylinder)
theta_body = np.linspace(0, 2*np.pi, 20)
z_body = np.linspace(0, 1.8, 10)
theta_body, z_body = np.meshgrid(theta_body, z_body)
body_r = 0.25
x_body = subject_x + body_r * np.cos(theta_body)
y_body = subject_y + body_r * np.sin(theta_body)

fig.add_trace(
    go.Surface(
        x=x_body, y=y_body, z=z_body,
        opacity=0.5,
        colorscale=[[0, 'pink'], [1, 'pink']],
        showscale=False,
        name='피사체',
        hoverinfo='skip'
    ),
    row=1, col=2
)

# Update layout
fig.update_layout(
    title={
        'text': '카메라 배치 시각화 (현실 좌표계)<br><sub>◇ = 카메라 | → = 시선 방향 | ● = 피사체</sub>',
        'x': 0.5,
        'font': dict(size=18)
    },
    width=1600,
    height=800,
    showlegend=True
)

# Update 2D axes
fig.update_xaxes(title_text='X (좌우, m)', scaleanchor='y', scaleratio=1, row=1, col=1)
fig.update_yaxes(title_text='Y (전방, m)', row=1, col=1)

# Update 3D scene
fig.update_scenes(
    xaxis_title='X (좌우, m)',
    yaxis_title='Y (전방, m)',
    zaxis_title='Z (높이, m)',
    aspectmode='data',
    camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
    row=1, col=2
)

# Save
output_path = Path('camera_calibration/camera_layout_visualization.html')
fig.write_html(str(output_path))
print(f"[OK] 시각화 저장됨: {output_path}")

# Also create a simple top-down PNG
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig_png, ax = plt.subplots(figsize=(12, 10))

# Draw cameras
for i, cam in enumerate(cam_names):
    pos = positions[i]
    vdir = real_viewing_dirs[i]
    vdir_norm = vdir / np.linalg.norm(vdir) * 1.0
    
    # Camera marker
    ax.scatter(pos[0], pos[1], s=300, c=colors[i], marker='D', 
               edgecolors='white', linewidth=2, zorder=10)
    ax.annotate(cam, (pos[0], pos[1] + 0.3), ha='center', fontsize=10, fontweight='bold')
    
    # Viewing direction arrow
    ax.annotate('', xy=(pos[0] + vdir_norm[0], pos[1] + vdir_norm[1]), xytext=(pos[0], pos[1]),
                arrowprops=dict(arrowstyle='->', color=colors[i], lw=3))

# Subject
ax.scatter(subject_x, subject_y, s=500, c='magenta', marker='o', 
           edgecolors='white', linewidth=3, zorder=10, label='피사체')
ax.annotate('피사체', (subject_x, subject_y - 0.5), ha='center', fontsize=12, fontweight='bold')

# Semicircle guide
ax.plot(circle_x, circle_y, 'k--', alpha=0.3, linewidth=1)

ax.set_xlabel('X (좌우, m)', fontsize=12)
ax.set_ylabel('Y (전방, m)', fontsize=12)
ax.set_title('카메라 배치 (위에서 본 모습)\n◇ = 카메라 | → = 시선 방향', fontsize=14)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
ax.set_xlim(-5, 4)
ax.set_ylim(-1, 8)

# Height annotations
for i, cam in enumerate(cam_names):
    height = positions[i, 2]
    ax.annotate(f'H={height:.2f}m', (positions[i, 0], positions[i, 1] - 0.4), 
                ha='center', fontsize=8, color='gray')

plt.tight_layout()
png_path = Path('camera_calibration/camera_layout_topdown.png')
plt.savefig(png_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"[OK] PNG 저장됨: {png_path}")

print("\n카메라 배치 요약:")
print("-" * 50)
for i, cam in enumerate(cam_names):
    pos = positions[i]
    angle = np.degrees(np.arctan2(pos[0] - subject_x, pos[1] - subject_y))
    dist = np.sqrt((pos[0] - subject_x)**2 + (pos[1] - subject_y)**2)
    print(f"{cam}: 거리={dist:.2f}m, 각도={angle:+.1f}°, 높이={pos[2]:.2f}m")
