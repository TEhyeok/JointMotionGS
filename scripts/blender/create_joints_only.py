"""
Create Animated Humanoid Skeleton - Joints Only (No Bones)
Body (23) + Left Hand (21) + Right Hand (21) = 65 joints
"""
import bpy
import json
from mathutils import Vector

# Configuration
SKELETON_JSON = r"C:\Users\USER\test1\skeleton_3d_smoothed.json"
OUTPUT_BLEND = r"C:\Users\USER\test1\experiment data\cut_out\sapiens_skeleton_videos\humanoid_joints_only.blend"

# All joints to include
ALL_JOINTS = list(range(23)) + list(range(91, 133))  # Body + Hands

JOINT_NAMES = {
    0: "Nose", 1: "L_Eye", 2: "R_Eye", 3: "L_Ear", 4: "R_Ear",
    5: "L_Shoulder", 6: "R_Shoulder", 7: "L_Elbow", 8: "R_Elbow",
    9: "L_Wrist", 10: "R_Wrist", 11: "L_Hip", 12: "R_Hip",
    13: "L_Knee", 14: "R_Knee", 15: "L_Ankle", 16: "R_Ankle",
    17: "L_BigToe", 18: "L_SmallToe", 19: "L_Heel",
    20: "R_BigToe", 21: "R_SmallToe", 22: "R_Heel",
    91: "LH_Wrist", 92: "LH_Thumb1", 93: "LH_Thumb2", 94: "LH_Thumb3", 95: "LH_Thumb4",
    96: "LH_Index1", 97: "LH_Index2", 98: "LH_Index3", 99: "LH_Index4",
    100: "LH_Middle1", 101: "LH_Middle2", 102: "LH_Middle3", 103: "LH_Middle4",
    104: "LH_Ring1", 105: "LH_Ring2", 106: "LH_Ring3", 107: "LH_Ring4",
    108: "LH_Pinky1", 109: "LH_Pinky2", 110: "LH_Pinky3", 111: "LH_Pinky4",
    112: "RH_Wrist", 113: "RH_Thumb1", 114: "RH_Thumb2", 115: "RH_Thumb3", 116: "RH_Thumb4",
    117: "RH_Index1", 118: "RH_Index2", 119: "RH_Index3", 120: "RH_Index4",
    121: "RH_Middle1", 122: "RH_Middle2", 123: "RH_Middle3", 124: "RH_Middle4",
    125: "RH_Ring1", 126: "RH_Ring2", 127: "RH_Ring3", 128: "RH_Ring4",
    129: "RH_Pinky1", 130: "RH_Pinky2", 131: "RH_Pinky3", 132: "RH_Pinky4",
}

def load_skeleton_data():
    print(f"Loading {SKELETON_JSON}...")
    with open(SKELETON_JSON) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} frames")
    return data

def get_joint_position(frame_data, joint_id):
    for joint in frame_data['joints']:
        if joint['id'] == joint_id:
            if joint['x'] is not None:
                return Vector((joint['x'], joint['y'], joint['z']))
    return None

def create_joint_spheres(skeleton_data):
    print("Creating joint markers...")
    
    col_name = "Joint_Markers"
    if col_name in bpy.data.collections:
        col = bpy.data.collections[col_name]
        for obj in col.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(col)
    
    col = bpy.data.collections.new(col_name)
    bpy.context.scene.collection.children.link(col)
    
    # Create template sphere
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.02, location=(0, 0, 0))
    template = bpy.context.active_object
    template_mesh = template.data
    for c in template.users_collection:
        c.objects.unlink(template)
    
    spheres = {}
    for j_id in ALL_JOINTS:
        name = JOINT_NAMES.get(j_id, f"Joint_{j_id}")
        obj = bpy.data.objects.new(name, template_mesh)
        col.objects.link(obj)
        spheres[j_id] = obj
    
    # Animate
    scene = bpy.context.scene
    for frame_idx, frame_data in enumerate(skeleton_data):
        scene.frame_set(frame_idx)
        for j_id, obj in spheres.items():
            pos = get_joint_position(frame_data, j_id)
            if pos:
                obj.location = pos
                obj.keyframe_insert(data_path="location", index=-1)
    
    print(f"  Created {len(spheres)} joint markers (NO bones)")
    return spheres

def main():
    print("=" * 60)
    print("Creating Joints Only (No Bone Connections)")
    print("=" * 60)
    
    # Clear scene
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    
    # Load data
    skeleton_data = load_skeleton_data()
    
    # Set frame range
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = len(skeleton_data) - 1
    
    # Create only joints (no bones)
    create_joint_spheres(skeleton_data)
    
    # Save
    print(f"\nSaving to {OUTPUT_BLEND}...")
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    
    print("\n" + "=" * 60)
    print("COMPLETE!")
    print(f"Total joints: {len(ALL_JOINTS)}")
    print("=" * 60)

if __name__ == "__main__":
    main()
