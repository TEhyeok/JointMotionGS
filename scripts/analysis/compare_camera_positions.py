"""
Compare camera positions: Original vs Z=1.5m for all cameras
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

# Load camera poses
with open('camera_calibration/camera_poses.json') as f:
    data = json.load(f)

print("=" * 60)
print("카메라 위치 비교: Original vs Z=1.5m")
print("=" * 60)

print("\n현재 카메라 위치 (DA3 추정값):")
print(f"{'Camera':<8} {'X':>10} {'Y':>10} {'Z':>10}")
print("-" * 40)
for cam_name, cam_data in sorted(data['cameras'].items()):
    pos = cam_data['position']
    print(f"{cam_name:<8} {pos[0]:>10.3f} {pos[1]:>10.3f} {pos[2]:>10.3f}")

print("\nZ값을 모두 1.5m로 맞추면:")
print(f"{'Camera':<8} {'X':>10} {'Y':>10} {'Z':>10}")
print("-" * 40)
for cam_name, cam_data in sorted(data['cameras'].items()):
    pos = cam_data['position']
    print(f"{cam_name:<8} {pos[0]:>10.3f} {pos[1]:>10.3f} {1.5:>10.3f}")

# Create comparison visualization
fig = go.Figure()

colors = ['red', 'orange', 'gold', 'green', 'cyan', 'blue', 'purple']
cam_names = sorted(data['cameras'].keys())

# Original positions
orig_positions = np.array([data['cameras'][c]['position'] for c in cam_names])

# Z=1.5m positions
fixed_positions = orig_positions.copy()
fixed_positions[:, 2] = 1.5  # Set all Z to 1.5m

# Plot original positions (solid diamonds)
fig.add_trace(go.Scatter3d(
    x=orig_positions[:, 0],
    y=orig_positions[:, 1],
    z=orig_positions[:, 2],
    mode='markers+text',
    marker=dict(
        size=12,
        color=[colors[i % len(colors)] for i in range(len(cam_names))],
        symbol='diamond',
        line=dict(color='white', width=2)
    ),
    text=[f"{c} (orig)" for c in cam_names],
    textposition="top center",
    name='Original (DA3)',
    hovertemplate='<b>%{text}</b><br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}<extra></extra>'
))

# Plot Z=1.5m positions (hollow circles)
fig.add_trace(go.Scatter3d(
    x=fixed_positions[:, 0],
    y=fixed_positions[:, 1],
    z=fixed_positions[:, 2],
    mode='markers+text',
    marker=dict(
        size=12,
        color=[colors[i % len(colors)] for i in range(len(cam_names))],
        symbol='circle-open',
        line=dict(width=3)
    ),
    text=[f"{c} (Z=1.5)" for c in cam_names],
    textposition="bottom center",
    name='Z=1.5m Fixed',
    hovertemplate='<b>%{text}</b><br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}<extra></extra>'
))

# Draw lines connecting original to fixed positions
for i, cam_name in enumerate(cam_names):
    fig.add_trace(go.Scatter3d(
        x=[orig_positions[i, 0], fixed_positions[i, 0]],
        y=[orig_positions[i, 1], fixed_positions[i, 1]],
        z=[orig_positions[i, 2], fixed_positions[i, 2]],
        mode='lines',
        line=dict(color='gray', width=2, dash='dash'),
        showlegend=False,
        hoverinfo='skip'
    ))

# Add Z=1.5m plane
xx, yy = np.meshgrid(np.linspace(-4, 3, 10), np.linspace(-1, 7, 10))
zz = np.ones_like(xx) * 1.5

fig.add_trace(go.Surface(
    x=xx, y=yy, z=zz,
    opacity=0.2,
    colorscale=[[0, 'lightblue'], [1, 'lightblue']],
    showscale=False,
    name='Z=1.5m Plane'
))

# Add viewing direction arrows for original positions
for i, cam_name in enumerate(cam_names):
    cam_data = data['cameras'][cam_name]
    pos = np.array(cam_data['position'])
    direction = np.array(cam_data['viewing_direction'])
    
    arrow_end = pos + direction * 0.5
    
    fig.add_trace(go.Scatter3d(
        x=[pos[0], arrow_end[0]],
        y=[pos[1], arrow_end[1]],
        z=[pos[2], arrow_end[2]],
        mode='lines',
        line=dict(color=colors[i % len(colors)], width=4),
        showlegend=False,
        hoverinfo='skip'
    ))

fig.update_layout(
    title={
        'text': 'Camera Position Comparison<br><sub>◆ Original (DA3) vs ○ Z=1.5m Fixed | 파란 평면 = Z=1.5m</sub>',
        'x': 0.5
    },
    scene=dict(
        xaxis_title='X (m)',
        yaxis_title='Y (m)',  
        zaxis_title='Z (m)',
        aspectmode='data',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))
    ),
    width=1400,
    height=900,
    showlegend=True
)

output_path = Path('camera_calibration/camera_comparison_z15.html')
fig.write_html(str(output_path))
print(f"\n[OK] 비교 시각화 저장됨: {output_path}")

# Analysis
print("\n" + "=" * 60)
print("분석")
print("=" * 60)
print(f"\n현재 Z값 범위: {orig_positions[:, 2].min():.2f}m ~ {orig_positions[:, 2].max():.2f}m")
print(f"Z값 표준편차: {orig_positions[:, 2].std():.2f}m")
print(f"\nZ=1.5m로 맞추면 모든 카메라가 같은 높이 평면에 배치됩니다.")
print("이는 카메라가 원형/반원형으로 피사체를 둘러싼 설정을 가정합니다.")
