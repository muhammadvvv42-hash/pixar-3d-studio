"""
Main Headless Blender 4.2 LTS Episode Renderer for Pixar 3D Studio.
Usage:
  blender -b --python engine/render_episode.py -- \
    --avatar /content/brunette.glb \
    --rhubarb /content/lipsync.json \
    --out-dir /content/frames \
    --duration 5.0 --fps 24 --samples 32 --width 720 --height 1280
"""
import argparse
import math
import os
import sys
import bpy
from mathutils import Vector

# Ensure local engine modules are importable when invoked by Blender
ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from pixar_shaders import (
    configure_cycles_gpu,
    setup_compositor_bloom,
    upgrade_avatar_to_pixar_shaders,
    build_pixar_kitchen_set,
)
from lipsync_rhubarb import (
    relax_tpose_arms,
    apply_rhubarb_lipsync,
    apply_procedural_pixar_acting,
)


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--avatar", required=True, help="Path to rigged .glb/.vrm avatar")
    p.add_argument("--rhubarb", required=True, help="Path to Rhubarb lip-sync JSON")
    p.add_argument("--out-dir", required=True, help="Output directory for rendered PNG frames")
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=1280)
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_head_world_position(armature, meshes):
    """Find exact world position of character's head/eyes for Pixar closeup framing."""
    if armature and armature.type == "ARMATURE":
        for cand in ("Head", "head", "Neck", "neck"):
            for bone in armature.data.bones:
                if bone.name.endswith(cand):
                    pos = armature.matrix_world @ bone.head_local
                    return Vector((pos.x, pos.y, pos.z + 0.08))

    # Fallback to top 12% of mesh bounding box
    max_z = -1e9
    min_z = 1e9
    xs, ys = [], []
    for m in meshes:
        if m.type == "MESH":
            for corner in m.bound_box:
                wc = m.matrix_world @ Vector(corner)
                max_z = max(max_z, wc.z)
                min_z = min(min_z, wc.z)
                xs.append(wc.x)
                ys.append(wc.y)
    cx = sum(xs) / max(1, len(xs))
    cy = sum(ys) / max(1, len(ys))
    return Vector((cx, cy, min_z + (max_z - min_z) * 0.87))


def setup_pixar_camera(head_pos, total_frames=120, fps=24):
    """Create vertical 9:16 85mm Pixar portrait lens with shallow f/1.8 bokeh + smooth dolly-in."""
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(head_pos.x, head_pos.y, head_pos.z - 0.04))
    target = bpy.context.active_object
    target.name = "CameraFocusTarget"

    cam_start = Vector((head_pos.x + 0.06, head_pos.y - 1.38, head_pos.z - 0.02))
    cam_end = Vector((head_pos.x - 0.04, head_pos.y - 1.18, head_pos.z - 0.01))

    bpy.ops.object.camera_add(location=cam_start)
    cam = bpy.context.active_object
    cam.name = "PixarMainCamera"
    bpy.context.scene.camera = cam

    # 75mm portrait cinema lens + f/1.8 Depth of Field focused tightly on face
    cam.data.lens = 72.0
    cam.data.sensor_width = 36.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = target
    cam.data.dof.aperture_fstop = 1.8

    # Track-To constraint locked cleanly onto character face
    c = cam.constraints.new(type="TRACK_TO")
    c.target = target
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"

    # Subtle cinematic dolly-in + tiny organic float
    cam.location = cam_start
    cam.keyframe_insert(data_path="location", frame=1)
    mid = (cam_start + cam_end) * 0.5 + Vector((0.02, 0.0, 0.015))
    cam.location = mid
    cam.keyframe_insert(data_path="location", frame=max(2, total_frames // 2))
    cam.location = cam_end
    cam.keyframe_insert(data_path="location", frame=total_frames)

    return cam


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    total_frames = max(1, int(round(args.duration * args.fps)))

    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = total_frames

    configure_cycles_gpu(
        scene,
        samples=args.samples,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    setup_compositor_bloom(scene)

    print(f"[PixarStudio] Importing 3D avatar: {args.avatar}")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=args.avatar)
    imported = [o for o in bpy.data.objects if o not in before]

    armature = next((o for o in imported if o.type == "ARMATURE"), None)
    meshes = [o for o in imported if o.type == "MESH"]
    print(f"[PixarStudio] Imported {len(meshes)} meshes, armature={armature.name if armature else None}")

    # Apply Pixar Cycles Look-Dev shaders (SSS skin, glossy eyes, woven cloth)
    upgrade_avatar_to_pixar_shaders(imported)

    # Relax T-pose into natural standing posture
    relax_tpose_arms(armature)

    # Build cozy Pixar kitchen backdrop + 3-point warm/cool rim lighting
    bpy.context.view_layer.update()
    head_pos = get_head_world_position(armature, meshes)
    floor_z = max(0.0, head_pos.z - 1.55)
    build_pixar_kitchen_set(center_z=floor_z)

    # Apply frame-accurate Rhubarb Lip Sync + procedural Pixar acting
    cues = apply_rhubarb_lipsync(meshes, args.rhubarb, fps=args.fps, total_frames=total_frames)
    apply_procedural_pixar_acting(armature, meshes, cues, fps=args.fps, total_frames=total_frames)

    # Setup 9:16 cinema camera focused on face with bokeh
    setup_pixar_camera(head_pos, total_frames=total_frames, fps=args.fps)

    # Render PNG sequence with live per-frame progress so Colab never idles out
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    print(f"[PixarStudio] Starting Cycles GPU render: {total_frames} frames @ {args.width}x{args.height} ({args.samples} samples)...", flush=True)
    import time
    t0 = time.time()
    for fr in range(1, total_frames + 1):
        scene.frame_set(fr)
        frame_path = os.path.join(args.out_dir, f"frame_{fr:04d}.png")
        scene.render.filepath = frame_path
        bpy.ops.render.render(write_still=True)
        if fr == 1 or fr % 10 == 0 or fr == total_frames:
            elapsed = time.time() - t0
            per_f = elapsed / fr
            eta = per_f * (total_frames - fr)
            print(f"[PixarStudio] Кадр {fr}/{total_frames} готов ({per_f:.2f} сек/кадр, осталось ~{eta:.0f} сек)", flush=True)
    print("[PixarStudio] Render finished successfully!", flush=True)


if __name__ == "__main__":
    main()
