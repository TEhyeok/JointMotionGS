"""
Create Animated Humanoid Skeleton with Bones
Uses our skeleton data to directly animate a bone-based armature.
No external add-ons required.
"""
import bpy
import json
import os
from mathutils import Vector

# Configuration
SKELETON_JSON = r"C:\Users\USER\test1\skeleton_3d_smoothed.json"
OUTPUT_BLEND = r"C:\Users\USER\test1\experiment data\cut_out\sapiens_skeleton_videos\humanoid_animated.blend"

# Bone connections (Sapiens indices)
# Format: (parent_idx, child_idx, bone_name)
BONE_CONNECTIONS = [
    # Spine
    (11, 12, "pelvis"),      # L_Hip to R_Hip (center)
    (None, 0, "head"),       # Root to Nose
    
    # Left Arm
    (5, 7, "upper_arm_L"),   # L_Shoulder to L_Elbow
    (7, 9, "forearm_L"),     # L_Elbow to L_Wrist
    
    # Right Arm
    (6, 8, "upper_arm_R"),   # R_Shoulder to R_Elbow
    (8, 10, "forearm_R"),    # R_Elbow to R_Wrist
    
    # Left Leg
    (11, 13, "thigh_L"),     # L_Hip to L_Knee
    (13, 15, "shin_L"),      # L_Knee to L_Ankle
    
    # Right Leg
    (12, 14, "thigh_R"),     # R_Hip to R_Knee
    (14, 16, "shin_R"),      # R_Knee to R_Ankle
    
    # Torso
    (11, 5, "torso_L"),      # L_Hip to L_Shoulder
    (12, 6, "torso_R"),      # R_Hip to R_Shoulder
    (5, 6, "shoulders"),     # L_Shoulder to R_Shoulder
]

def load_skeleton_data():
    print(f"Loading {SKELETON_JSON}...")
    with open(SKELETON_JSON) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} frames")
    return data

def get_joint_position(frame_data, joint_id):
    """Get position of a joint from frame data."""
    for joint in frame_data['joints']:
        if joint['id'] == joint_id:
            if joint['x'] is not None:
                return Vector((joint['x'], joint['y'], joint['z']))
    return None

def create_animated_armature(skeleton_data):
    """Create armature with bones animated by skeleton data."""
    print("Creating armature...")
    
    # Clear scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    
    # Create armature
    bpy.ops.object.armature_add(enter_editmode=False, location=(0, 0, 0))
    armature_obj = bpy.context.active_object
    armature_obj.name = "Humanoid_Skeleton"
    armature = armature_obj.data
    armature.name = "Humanoid_Armature"
    
    # Get first frame for initial bone positions
    first_frame = skeleton_data[0]
    
    # Enter edit mode to create bones
    bpy.ops.object.mode_set(mode='EDIT')
    
    # Remove default bone
    for bone in armature.edit_bones:
        armature.edit_bones.remove(bone)
    
    # Create bones based on connections
    bones_created = {}
    
    for parent_idx, child_idx, bone_name in BONE_CONNECTIONS:
        # Get positions
        if parent_idx is not None:
            head_pos = get_joint_position(first_frame, parent_idx)
        else:
            # Use child position offset for root bones
            head_pos = get_joint_position(first_frame, child_idx)
            if head_pos:
                head_pos = head_pos - Vector((0, 0, 0.1))
        
        tail_pos = get_joint_position(first_frame, child_idx)
        
        if head_pos and tail_pos:
            bone = armature.edit_bones.new(bone_name)
            bone.head = head_pos
            bone.tail = tail_pos
            bones_created[bone_name] = (parent_idx, child_idx)
            print(f"  Created bone: {bone_name}")
    
    bpy.ops.object.mode_set(mode='OBJECT')
    
    # Now animate the bones
    print("Animating bones...")
    
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = len(skeleton_data) - 1
    
    bpy.ops.object.mode_set(mode='POSE')
    
    for frame_idx, frame_data in enumerate(skeleton_data):
        scene.frame_set(frame_idx)
        
        for bone_name, (parent_idx, child_idx) in bones_created.items():
            pose_bone = armature_obj.pose.bones.get(bone_name)
            if not pose_bone:
                continue
            
            # Get target positions
            if parent_idx is not None:
                head_pos = get_joint_position(frame_data, parent_idx)
            else:
                head_pos = get_joint_position(frame_data, child_idx)
                if head_pos:
                    head_pos = head_pos - Vector((0, 0, 0.1))
            
            tail_pos = get_joint_position(frame_data, child_idx)
            
            if head_pos and tail_pos:
                # Move bone head to target position
                # We need to set the bone's location in pose mode
                pose_bone.location = head_pos - Vector(pose_bone.bone.head_local)
                pose_bone.keyframe_insert(data_path="location", index=-1)
    
    bpy.ops.object.mode_set(mode='OBJECT')
    
    return armature_obj

def create_joint_spheres(skeleton_data):
    """Also create spheres at joint positions for visibility."""
    print("Creating joint markers...")
    
    # Create collection
    col_name = "Joint_Markers"
    if col_name in bpy.data.collections:
        col = bpy.data.collections[col_name]
        for obj in col.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(col)
    
    col = bpy.data.collections.new(col_name)
    bpy.context.scene.collection.children.link(col)
    
    # Create spheres for main body joints (0-22)
    joint_names = {
        0: "Nose", 5: "L_Shoulder", 6: "R_Shoulder",
        7: "L_Elbow", 8: "R_Elbow", 9: "L_Wrist", 10: "R_Wrist",
        11: "L_Hip", 12: "R_Hip", 13: "L_Knee", 14: "R_Knee",
        15: "L_Ankle", 16: "R_Ankle"
    }
    
    # Create template sphere
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=(0, 0, 0))
    template = bpy.context.active_object
    template_mesh = template.data
    
    spheres = {}
    for j_id, name in joint_names.items():
        obj = bpy.data.objects.new(f"Joint_{name}", template_mesh)
        col.objects.link(obj)
        spheres[j_id] = obj
    
    # Remove template from scene
    bpy.data.objects.remove(template)
    
    # Animate spheres
    scene = bpy.context.scene
    for frame_idx, frame_data in enumerate(skeleton_data):
        scene.frame_set(frame_idx)
        
        for j_id, obj in spheres.items():
            pos = get_joint_position(frame_data, j_id)
            if pos:
                obj.location = pos
                obj.keyframe_insert(data_path="location", index=-1)
    
    return spheres

def create_bone_cylinders(skeleton_data):
    """Create cylinder meshes between joints for better visualization."""
    print("Creating bone cylinders...")
    
    col_name = "Bone_Cylinders"
    if col_name in bpy.data.collections:
        col = bpy.data.collections[col_name]
        for obj in col.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(col)
    
    col = bpy.data.collections.new(col_name)
    bpy.context.scene.collection.children.link(col)
    
    # Bone definitions (same as BONE_CONNECTIONS but filtered)
    bones = [
        (5, 7, "UpperArm_L"), (7, 9, "Forearm_L"),
        (6, 8, "UpperArm_R"), (8, 10, "Forearm_R"),
        (11, 13, "Thigh_L"), (13, 15, "Shin_L"),
        (12, 14, "Thigh_R"), (14, 16, "Shin_R"),
        (11, 5, "Torso_L"), (12, 6, "Torso_R"),
        (5, 6, "Shoulders"), (11, 12, "Hips"),
    ]
    
    # Create template cylinder mesh
    bpy.ops.mesh.primitive_cylinder_add(radius=0.015, depth=1, location=(0, 0, 0))
    template_cyl = bpy.context.active_object
    cyl_mesh = template_cyl.data
    # Remove the template object from the scene (we just keep the mesh)
    # Check which collection it is in to safely remove
    for c in template_cyl.users_collection:
        c.objects.unlink(template_cyl)
    
    cylinders = {}
    
    for start_idx, end_idx, name in bones:
        # Create object with shared mesh
        cyl = bpy.data.objects.new(f"Bone_{name}", cyl_mesh)
        col.objects.link(cyl)
        
        cylinders[(start_idx, end_idx)] = cyl
    
    # Animate cylinders
    scene = bpy.context.scene
    from mathutils import Matrix
    import math
    
    for frame_idx, frame_data in enumerate(skeleton_data):
        scene.frame_set(frame_idx)
        
        for (start_idx, end_idx), cyl in cylinders.items():
            start_pos = get_joint_position(frame_data, start_idx)
            end_pos = get_joint_position(frame_data, end_idx)
            
            if start_pos and end_pos:
                # Calculate midpoint, length, and rotation
                midpoint = (start_pos + end_pos) / 2
                direction = end_pos - start_pos
                length = direction.length
                
                if length > 0.001:
                    # Set location to midpoint
                    cyl.location = midpoint
                    
                    # Scale Z to bone length
                    cyl.scale = (1, 1, length)
                    
                    # Calculate rotation to point from start to end
                    up = Vector((0, 0, 1))
                    direction.normalize()
                    
                    # Rotation from Z-up to direction
                    rot_quat = up.rotation_difference(direction)
                    cyl.rotation_euler = rot_quat.to_euler()
                    
                    # Insert keyframes
                    cyl.keyframe_insert(data_path="location", index=-1)
                    cyl.keyframe_insert(data_path="rotation_euler", index=-1)
                    cyl.keyframe_insert(data_path="scale", index=-1)

def main():
    print("=" * 60)
    print("Creating Animated Humanoid")
    print("=" * 60)
    
    # Load data
    skeleton_data = load_skeleton_data()
    
    # Set scene frame range
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = len(skeleton_data) - 1
    
    # Create visualization
    create_joint_spheres(skeleton_data)
    create_bone_cylinders(skeleton_data)
    
    # Save
    print(f"\nSaving to {OUTPUT_BLEND}...")
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print("=" * 60)

if __name__ == "__main__":
    main()
