"""
Import Sapiens 3D Skeleton to Blender
Run this script INSIDE Blender (Scripting workspace).
"""
import bpy
import json
import os

# Path to your JSON file (Must be absolute path or use double backslashes on Windows)
JSON_PATH = r"C:\Users\USER\test1\skeleton_3d_smoothed.json"

def create_skeleton_animation():
    print(f"Loading {JSON_PATH}...")
    
    if not os.path.exists(JSON_PATH):
        print("Error: File not found.")
        return

    with open(JSON_PATH, 'r') as f:
        data = json.load(f)
        
    if not data:
        print("Error: No data.")
        return
        
    # Clear existing objects in collection "Sapiens_Skeleton"
    col_name = "Sapiens_Skeleton"
    if col_name in bpy.data.collections:
        col = bpy.data.collections[col_name]
        for obj in col.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(col)
        
    # Create new collection
    col = bpy.data.collections.new(col_name)
    bpy.context.scene.collection.children.link(col)
    
    # Create objects for 308 joints (Spheres)
    # We create them once and animate them.
    joints_objs = {} # key: id, value: object
    
    # Finding max joints ID to be sure
    max_id = 308 
    
    # Scale factor for visualization (Meters)
    radius = 0.02
    
    print("Creating joint objects...")
    
    # Disable UI update for speed
    # bpy.context.view_layer.update() # Call only when needed
    
    for j_id in range(max_id):
        mesh = bpy.data.meshes.new(f"Joint_{j_id}_Mesh")
        obj = bpy.data.objects.new(f"Joint_{j_id}", mesh)
        
        # Add basic sphere geometry (using bmesh or primitive operator is slow)
        # Faster: Use an empty or assign a shared mesh later.
        # Let's use an ICO SPHERE primitive for one, and duplicate data?
        # Actually, creating 300 primitives is fast enough.
        
        col.objects.link(obj)
        joints_objs[j_id] = obj
        
    # Create one mesh data for all spheres to save memory
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=(0,0,0))
    template_obj = bpy.context.active_object
    template_mesh = template_obj.data
    bpy.data.collections['Collection'].objects.unlink(template_obj) # Remove from default col
    
    for j_id in range(max_id):
        joints_objs[j_id].data = template_mesh
        
    # Animate
    print("Animating frames...")
    
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end = len(data) - 1
    
    for frame_idx, frame_data in enumerate(data):
        scene.frame_set(frame_idx)
        
        for joint in frame_data['joints']:
            j_id = joint['id']
            x = joint['x']
            y = joint['y']
            z = joint['z']
            
            if j_id in joints_objs:
                obj = joints_objs[j_id]
                
                if x is not None and y is not None and z is not None:
                    # Blender uses Z-up, Y-forward? 
                    # Our data: Sapiens/DA3. DA3 "real_world (X=left/right, Y=forward, Z=height)"
                    # So (x, y, z) maps directly to Blender (x, y, z) usually.
                    # But sometimes Y is depth.
                    # Let's assume direct mapping first.
                    
                    obj.location = (x, y, z)
                    obj.keyframe_insert(data_path="location", index=-1)
                    
                    # Ensure visibility
                    # obj.hide_viewport = False
                    # obj.hide_render = False
                    # obj.keyframe_insert(data_path="hide_viewport")
                    # obj.keyframe_insert(data_path="hide_render")
                else:
                    # Hide if no data
                    # obj.hide_viewport = True
                    # obj.hide_render = True
                    # obj.keyframe_insert(data_path="hide_viewport")
                    pass

    # Save to file (For CLI usage)
    OUTPUT_BLEND = r"C:\Users\USER\test1\sapiens_3d_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    print(f"Saved to {OUTPUT_BLEND}")

    print("Done!")

if __name__ == "__main__":
    create_skeleton_animation()
