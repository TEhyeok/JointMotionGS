"""
Verify viewing directions and correct them to point towards subject
"""
import json
import numpy as np
from pathlib import Path

# Load camera poses
with open('camera_calibration/camera_poses.json') as f:
    data = json.load(f)

with open('camera_calibration/camera_poses_real_world.json') as f:
    real_data = json.load(f)

cameras = data['cameras']
cam_names = sorted(cameras.keys())

# Real-world positions
positions = np.array([real_data['cameras'][c]['position'] for c in cam_names])

# DA3 viewing directions
viewing_dirs = np.array([cameras[c]['viewing_direction'] for c in cam_names])

# Transform viewing directions to real-world coordinates
transform = np.array([
    [1, 0, 0],
    [0, 0, 1],
    [0, -1, 0]
])
real_viewing_dirs = viewing_dirs @ transform.T

print("=" * 70)
print("시선 방향 검증 및 수정")
print("=" * 70)

# Subject position - estimate from camera arrangement
# All cameras should look at roughly the same point
subject = np.array([0, 3, 1.0])  # X, Y, Z (approximate subject position)

print(f"\n피사체 추정 위치: X={subject[0]:.2f}m, Y={subject[1]:.2f}m, Z={subject[2]:.2f}m")
print()

print("[1] DA3 추정 시선 방향 vs 이상적 방향 비교")
print("-" * 70)

ideal_dirs = []
for i, cam in enumerate(cam_names):
    pos = positions[i]
    vdir = real_viewing_dirs[i]
    vdir_norm = vdir / np.linalg.norm(vdir)
    
    # Ideal direction: from camera to subject
    ideal = subject - pos
    ideal_norm = ideal / np.linalg.norm(ideal)
    ideal_dirs.append(ideal_norm)
    
    # Angle difference
    cos_angle = np.clip(np.dot(vdir_norm, ideal_norm), -1, 1)
    angle_diff = np.degrees(np.arccos(cos_angle))
    
    print(f"{cam}: DA3 방향 = ({vdir_norm[0]:>6.2f}, {vdir_norm[1]:>6.2f}, {vdir_norm[2]:>6.2f})")
    print(f"      이상적 방향 = ({ideal_norm[0]:>6.2f}, {ideal_norm[1]:>6.2f}, {ideal_norm[2]:>6.2f})")
    print(f"      각도 차이 = {angle_diff:.1f}°")
    print()

ideal_dirs = np.array(ideal_dirs)

print("[2] 수정된 시각화 생성 중...")

# Create visualization with CORRECTED viewing directions (towards subject)
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    
    colors = ['#FF4444', '#FF8C00', '#FFD700', '#32CD32', '#00CED1', '#4169E1', '#8A2BE2']
    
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
    
    # CORRECTED Viewing direction arrows (towards subject)
    for i, cam in enumerate(cam_names):
        pos = positions[i]
        vdir = ideal_dirs[i]  # Use IDEAL direction (towards subject)
        
        # Normalize and scale
        arrow_len = 1.2  # Arrow length in meters
        
        fig.add_trace(
            go.Scatter(
                x=[pos[0], pos[0] + vdir[0] * arrow_len],
                y=[pos[1], pos[1] + vdir[1] * arrow_len],
                mode='lines',
                line=dict(color=colors[i], width=4),
                showlegend=False,
                hoverinfo='skip'
            ),
            row=1, col=1
        )
        
        # Arrow head
        fig.add_annotation(
            x=pos[0] + vdir[0] * arrow_len,
            y=pos[1] + vdir[1] * arrow_len,
            ax=pos[0] + vdir[0] * arrow_len * 0.7,
            ay=pos[1] + vdir[1] * arrow_len * 0.7,
            xref='x', yref='y',
            axref='x', ayref='y',
            showarrow=True,
            arrowhead=2,
            arrowsize=1.5,
            arrowwidth=2,
            arrowcolor=colors[i]
        )
    
    # Subject position
    fig.add_trace(
        go.Scatter(
            x=[subject[0]],
            y=[subject[1]],
            mode='markers',
            marker=dict(size=40, color='magenta', symbol='circle',
                       line=dict(color='white', width=3)),
            name='피사체',
            hoverinfo='name'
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
            name='Floor',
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
    
    # CORRECTED Viewing directions in 3D (towards subject)
    for i, cam in enumerate(cam_names):
        pos = positions[i]
        vdir = ideal_dirs[i]
        
        fig.add_trace(
            go.Scatter3d(
                x=[pos[0], pos[0] + vdir[0] * 1.5],
                y=[pos[1], pos[1] + vdir[1] * 1.5],
                z=[pos[2], pos[2] + vdir[2] * 1.5],
                mode='lines',
                line=dict(color=colors[i], width=6),
                showlegend=False,
                hoverinfo='skip'
            ),
            row=1, col=2
        )
    
    # Subject in 3D (person shape)
    fig.add_trace(
        go.Scatter3d(
            x=[subject[0]],
            y=[subject[1]],
            z=[subject[2]],
            mode='markers',
            marker=dict(size=20, color='magenta', symbol='circle'),
            name='피사체',
            hoverinfo='name'
        ),
        row=1, col=2
    )
    
    # Subject body (cylinder)
    theta_body = np.linspace(0, 2*np.pi, 20)
    z_body = np.linspace(0, 1.8, 10)
    theta_body, z_body = np.meshgrid(theta_body, z_body)
    body_r = 0.3
    x_body = subject[0] + body_r * np.cos(theta_body)
    y_body = subject[1] + body_r * np.sin(theta_body)
    
    fig.add_trace(
        go.Surface(
            x=x_body, y=y_body, z=z_body,
            opacity=0.6,
            colorscale=[[0, '#FFB6C1'], [1, '#FFB6C1']],
            showscale=False,
            name='피사체',
            hoverinfo='skip'
        ),
        row=1, col=2
    )
    
    # Update layout
    fig.update_layout(
        title={
            'text': '카메라 배치 (수정된 시선 방향)<br><sub>◇ = 카메라 | → = 피사체를 향한 시선 | ● = 피사체</sub>',
            'x': 0.5,
            'font': dict(size=18)
        },
        width=1600,
        height=800,
        showlegend=True
    )
    
    # Update 2D axes
    fig.update_xaxes(title_text='X (m)', scaleanchor='y', scaleratio=1, row=1, col=1)
    fig.update_yaxes(title_text='Y (m)', row=1, col=1)
    
    # Update 3D scene
    fig.update_scenes(
        xaxis_title='X (m)',
        yaxis_title='Y (m)',
        zaxis_title='Z (m)',
        aspectmode='data',
        camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
        row=1, col=2
    )
    
    # Save
    output_path = Path('camera_calibration/camera_layout_corrected.html')
    fig.write_html(str(output_path))
    print(f"\n[OK] 수정된 시각화 저장됨: {output_path}")
    
except Exception as e:
    print(f"시각화 생성 실패: {e}")

print("\n" + "=" * 70)
print("결론")
print("=" * 70)
print("""
DA3가 추정한 viewing direction은 카메라의 '광학 축' 방향입니다.
실제 촬영 시 카메라가 정확히 피사체를 향하지 않았거나,
DA3의 좌표계 변환 과정에서 방향이 변형될 수 있습니다.

이상적인 시선 방향(카메라→피사체)으로 수정한 시각화를 생성했습니다.
""")
