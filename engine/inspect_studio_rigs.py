"""Inspect a Blender Studio CloudRig character (.blend) and render crisp Pixar studio previews.

Usage:
  blender -b --enable-autoexec character.blend --python-exit-code 1 \
      -P engine/inspect_studio_rigs.py -- --name rain --out-dir /path/to/rigs_studio
"""
import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Euler, Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--samples-full", type=int, default=32)
    p.add_argument("--samples-face", type=int, default=48)
    return p.parse_args(argv)


def configure_cycles_gpu(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = None
    for backend in ("CUDA", "OPTIX"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                chosen = backend
                break
        except Exception as exc:
            print(f"  [Cycles] backend {backend} unavailable: {exc}", flush=True)
    if chosen:
        scene.cycles.device = "GPU"
        print(f"  [Cycles] Active GPU backend: {chosen}", flush=True)
    else:
        scene.cycles.device = "CPU"
        print("  [Cycles] WARNING: falling back to CPU", flush=True)

    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8

    # Cap subdivision at level 2 so 12.7 GB Colab RAM never spikes
    scene.render.use_simplify = True
    scene.render.simplify_subdivision_render = 2
    scene.render.simplify_subdivision = min(scene.render.simplify_subdivision, 2)

    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False

    try:
        scene.view_settings.view_transform = "AgX"
        for look in ("AgX - Punchy", "AgX - Medium High Contrast", "None"):
            try:
                scene.view_settings.look = look
                break
            except Exception:
                continue
    except Exception:
        pass
    scene.view_settings.exposure = 0.15


def get_visible_character_meshes(scene):
    meshes = []
    for o in scene.objects:
        if o.type != "MESH":
            continue
        if o.hide_render or not o.visible_get():
            continue
        lname = o.name.lower()
        if any(k in lname for k in ("wgt", "widget", "cs-", "collider", "cage", "floor", "backdrop")):
            continue
        if len(o.data.polygons) == 0:
            continue
        meshes.append(o)
    return meshes


def compute_bounds(objs):
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in objs:
        ev = o.evaluated_get(deps)
        pts.extend(ev.matrix_world @ Vector(c) for c in ev.bound_box)
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def inspect_scene(scene, meshes):
    info = {
        "blender_version": bpy.app.version_string,
        "collections": [c.name for c in bpy.data.collections],
        "meshes": [],
        "curves": [
            {"name": o.name, "type": o.type, "materials": [m.name for m in getattr(o.data, "materials", []) if m]}
            for o in scene.objects if o.type in ("CURVES", "CURVE") and not o.hide_render
        ],
        "materials": [],
        "armatures": [],
    }
    deps = bpy.context.evaluated_depsgraph_get()
    for o in meshes:
        ev = o.evaluated_get(deps)
        pts = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
        lo = [round(min(p[i] for p in pts), 3) for i in range(3)]
        hi = [round(max(p[i] for p in pts), 3) for i in range(3)]
        skeys = []
        if o.data.shape_keys:
            skeys = [kb.name for kb in o.data.shape_keys.key_blocks]
        info["meshes"].append({
            "name": o.name,
            "verts": len(o.data.vertices),
            "faces": len(o.data.polygons),
            "materials": [m.name for m in o.data.materials if m],
            "particles": [ps.name for ps in o.particle_systems],
            "bbox_min": lo,
            "bbox_max": hi,
            "shape_keys_count": len(skeys),
            "shape_keys_sample": skeys[:25],
        })

    for m in bpy.data.materials:
        mat_info = {"name": m.name, "use_nodes": bool(m.use_nodes), "nodes": []}
        if m.use_nodes and m.node_tree:
            for n in m.node_tree.nodes:
                nd = {"name": n.name, "type": n.type}
                if n.type == "BSDF_PRINCIPLED":
                    bc = n.inputs.get("Base Color")
                    if bc:
                        nd["base_color"] = [round(float(x), 3) for x in bc.default_value]
                        nd["base_color_linked"] = bool(bc.is_linked)
                elif n.type == "TEX_IMAGE" and n.image:
                    nd["image"] = n.image.name
                elif n.type == "RGB":
                    nd["color"] = [round(float(x), 3) for x in n.outputs[0].default_value]
                mat_info["nodes"].append(nd)
        info["materials"].append(mat_info)

    kw = ("fk", "ik", "jaw", "lip", "mouth", "tongue", "eye", "lid", "brow", "cheek",
          "head", "neck", "chest", "torso", "spine", "arm", "hand", "prop", "mstr", "root", "smile", "teeth")
    for o in scene.objects:
        if o.type != "ARMATURE":
            continue
        pb_list = []
        props_bones = {}
        for pb in o.pose.bones:
            custom_keys = [k for k in pb.keys() if k != "_RNA_UI"]
            if custom_keys:
                props_bones[pb.name] = {k: str(pb[k])[:60] for k in custom_keys[:40]}
            ln = pb.name.lower()
            if any(w in ln for w in kw):
                pb_list.append(pb.name)
        info["armatures"].append({
            "name": o.name,
            "total_bones": len(o.pose.bones),
            "props_bones": props_bones,
            "control_bones": pb_list[:250],
        })
    return info


def relax_pose(scene):
    """Put CloudRig character into a friendly relaxed pose (arms lowered, slight head tilt)."""
    for o in scene.objects:
        if o.type != "ARMATURE":
            continue
        if o.animation_data:
            o.animation_data.action = None
        p = o.pose.bones.get("Properties_IKFK")
        if p is not None:
            for k in ("ik_arm_left", "ik_arm_right", "IK_Arm_L", "IK_Arm_R"):
                if k in p:
                    p[k] = 0.0
        for bname, deg in [
            ("FK-Upperarm.L", (0, 0, -52)),
            ("FK-Upperarm.R", (0, 0, -52)),
            ("FK-Forearm.L", (0, 0, -12)),
            ("FK-Forearm.R", (0, 0, -12)),
            ("FK-Head", (2, -5, 4)),
            ("MSTR-Chest", (0, 0, -3)),
        ]:
            pb = o.pose.bones.get(bname)
            if pb is not None:
                pb.rotation_mode = "XYZ"
                pb.rotation_euler = Euler([math.radians(a) for a in deg], "XYZ")
    scene.frame_set(1)
    bpy.context.view_layer.update()


def setup_studio_environment(scene, center, size):
    # Clean warm-dark studio world
    world = bpy.data.worlds.new("PixarStudioWorld")
    scene.world = world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.045, 0.055, 0.085, 1.0)
    bg.inputs["Strength"].default_value = 0.65
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Hide existing lights in rig file so our Pixar 3-point rig shines cleanly
    for o in list(scene.objects):
        if o.type == "LIGHT":
            o.hide_render = True

    target_empty = bpy.data.objects.new("StudioTarget", None)
    target_empty.location = center
    scene.collection.objects.link(target_empty)

    h = max(size.z, 1.5)
    lights_cfg = [
        ("PixarKey", (1.8, -2.6, center.z + h * 0.45), 320.0, 1.6, (1.0, 0.93, 0.86)),
        ("PixarFill", (-2.2, -2.0, center.z + h * 0.15), 110.0, 2.4, (0.78, 0.88, 1.0)),
        ("PixarRim", (0.7, 2.4, center.z + h * 0.60), 260.0, 1.4, (0.85, 0.92, 1.0)),
        ("EyeCatchlight", (0.25, -1.8, center.z + h * 0.55), 35.0, 0.25, (1.0, 0.98, 0.95)),
    ]
    for lname, loc, energy, lsize, color in lights_cfg:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = lsize
        ld.color = color
        lo = bpy.data.objects.new(lname, ld)
        lo.location = Vector(loc)
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    # Subtle studio floor sweep (context-free data API, works even if rig opens in Pose Mode)
    fz = center.z - size.z * 0.5
    fmesh = bpy.data.meshes.new("StudioFloorMesh")
    s = 6.0
    fmesh.from_pydata(
        [(center.x - s, center.y - s, fz), (center.x + s, center.y - s, fz),
         (center.x + s, center.y + s, fz), (center.x - s, center.y + s, fz)],
        [],
        [(0, 1, 2, 3)],
    )
    fmesh.update()
    floor = bpy.data.objects.new("StudioFloor", fmesh)
    scene.collection.objects.link(floor)
    mat = bpy.data.materials.new("StudioFloorMat")
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.06, 0.07, 0.10, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65
    floor.data.materials.append(mat)

    return target_empty


def create_camera(scene, name, loc, target_obj, lens=70.0, fstop=2.8):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.focus_object = target_obj
    cd.dof.aperture_fstop = fstop
    co = bpy.data.objects.new(name, cd)
    co.location = Vector(loc)
    co.rotation_euler = (target_obj.location - co.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(co)
    return co


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    scene = bpy.context.scene
    configure_cycles_gpu(scene)

    meshes = get_visible_character_meshes(scene)
    if not meshes:
        raise RuntimeError("No visible character meshes found in .blend!")
    print(f"=== Inspecting {args.name.upper()} ({len(meshes)} visible meshes) ===", flush=True)

    info = inspect_scene(scene, meshes)
    inspect_path = os.path.join(args.out_dir, f"{args.name}_inspect.json")
    with open(inspect_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"  Saved rig metadata -> {inspect_path}", flush=True)

    relax_pose(scene)
    lo, hi = compute_bounds(meshes)
    center = (lo + hi) * 0.5
    size = hi - lo
    print(f"  Bounds: lo={[round(v,2) for v in lo]}, hi={[round(v,2) for v in hi]}", flush=True)

    target_full = setup_studio_environment(scene, center, size)

    # 1) Full-body 3/4 portrait (auto-scaled on CPU so all 4 renders finish in ~45s!)
    is_gpu = (scene.cycles.device == "GPU")
    if not is_gpu:
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.adaptive_threshold = 0.03

    cam_full = create_camera(
        scene,
        "CamFull",
        loc=(center.x + size.z * 0.42, center.y - size.z * 2.05, center.z + size.z * 0.04),
        target_obj=target_full,
        lens=68.0,
        fstop=4.0,
    )
    scene.camera = cam_full
    scene.render.resolution_x = 720 if is_gpu else 512
    scene.render.resolution_y = 1080 if is_gpu else 768
    scene.render.resolution_percentage = 100
    scene.cycles.samples = args.samples_full if is_gpu else 18
    scene.render.image_settings.file_format = "PNG"
    full_path = os.path.join(args.out_dir, f"{args.name.upper()}_FULL.png")
    scene.render.filepath = full_path
    print(f"  Rendering full-body studio shot ({scene.render.resolution_x}x{scene.render.resolution_y}, {scene.cycles.samples} spp, {scene.cycles.device}) -> {full_path}...", flush=True)
    bpy.ops.render.render(write_still=True)

    # 2) Face close-up (top 14% of character height = eyes/face center)
    face_z = hi.z - size.z * 0.115
    target_face = bpy.data.objects.new("FaceTarget", None)
    target_face.location = Vector((center.x, center.y - 0.04, face_z))
    scene.collection.objects.link(target_face)
    cam_face = create_camera(
        scene,
        "CamFace",
        loc=(center.x + 0.16, center.y - 0.88, face_z + 0.02),
        target_obj=target_face,
        lens=85.0,
        fstop=2.2,
    )
    scene.camera = cam_face
    scene.render.resolution_x = 840 if is_gpu else 640
    scene.render.resolution_y = 840 if is_gpu else 640
    scene.cycles.samples = args.samples_face if is_gpu else 24
    face_path = os.path.join(args.out_dir, f"{args.name.upper()}_FACE.png")
    scene.render.filepath = face_path
    print(f"  Rendering Pixar face close-up ({scene.render.resolution_x}x{scene.render.resolution_y}, {scene.cycles.samples} spp, {scene.cycles.device}) -> {face_path}...", flush=True)
    bpy.ops.render.render(write_still=True)

    print(f"✅ Done inspecting and rendering {args.name.upper()}!", flush=True)


if __name__ == "__main__":
    main()
