"""Restyle Blender Studio Rain v4 -> Zoey and Snow v4 -> Max, and build the Pixar Evening Kitchen.

100% context-free (uses bmesh + bpy.data, never bpy.ops.mesh/object), safe in Blender 5.2 LTS headless mode
even when character rigs open in Pose Mode, and works on both CUDA GPU and free CPU runtimes.

Usage:
  blender -b --enable-autoexec rain.blend --python-exit-code 1 \
      -P engine/restyle_cast.py -- --mode zoey --out-dir /path/to/rigs_studio
  blender -b --enable-autoexec snow.blend --python-exit-code 1 \
      -P engine/restyle_cast.py -- --mode max --out-dir /path/to/rigs_studio
  blender -b --factory-startup --enable-autoexec --python-exit-code 1 \
      -P engine/restyle_cast.py -- --mode twoshot --out-dir /path/to/rigs_studio
"""
import argparse
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("zoey", "max", "twoshot"), required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--phone-tex", default="")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Cycles & Blender 5.2 LTS Setup
# ---------------------------------------------------------------------------

def configure_cycles(scene, cpu_samples=20, gpu_samples=44, exposure=-0.28):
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
        except Exception:
            continue

    is_gpu = chosen is not None
    scene.cycles.device = "GPU" if is_gpu else "CPU"
    print(f"  [Cycles] Device={scene.cycles.device} ({chosen or 'CPU'})", flush=True)

    scene.cycles.samples = gpu_samples if is_gpu else cpu_samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025 if is_gpu else 0.04
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6 if is_gpu else 4
    scene.cycles.diffuse_bounces = 3 if is_gpu else 2
    scene.cycles.glossy_bounces = 3 if is_gpu else 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6

    scene.render.use_simplify = True
    scene.render.simplify_subdivision_render = 2
    scene.render.simplify_subdivision = min(scene.render.simplify_subdivision, 2)
    scene.render.film_transparent = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.image_settings.file_format = "PNG"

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
    scene.view_settings.exposure = exposure
    return is_gpu


# ---------------------------------------------------------------------------
# Context-Free Mesh & Material Helpers (Pure bmesh / bpy.data)
# ---------------------------------------------------------------------------

def _enable_nodes(datablock):
    if hasattr(datablock, "use_nodes"):
        datablock.use_nodes = True
    return datablock.node_tree


def make_pbr_material(name, color, roughness=0.5, metallic=0.0, coat=0.0, sheen=0.0,
                      sss=0.0, sss_scale=0.012, emission=None, emission_strength=0.0,
                      noise_bump=0.0, noise_scale=80.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = _enable_nodes(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    if sss > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = sss_scale
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.22)
    if emission and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if noise_bump > 0.0:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = noise_bump
        bump.inputs["Distance"].default_value = 0.004
        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_bmesh_obj(scene, name, bm, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), mat=None, smooth=True):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(rot, "XYZ")
    obj.scale = Vector(scale)
    if mat is not None:
        obj.data.materials.append(mat)
    scene.collection.objects.link(obj)
    return obj


def add_box(scene, name, loc, size, rot=(0, 0, 0), bevel=0.0, mat=None, smooth=False):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=3, affect="EDGES")
    return _add_bmesh_obj(scene, name, bm, loc=loc, rot=rot, mat=mat, smooth=smooth or bevel > 0.0)


def add_cylinder(scene, name, loc, radius, depth, rot=(0, 0, 0), segs=24, mat=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=radius, radius2=radius, depth=depth
    )
    return _add_bmesh_obj(scene, name, bm, loc=loc, rot=rot, mat=mat, smooth=True)


def add_cone(scene, name, loc, r1, r2, depth, rot=(0, 0, 0), segs=32, mat=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=r1, radius2=r2, depth=depth
    )
    return _add_bmesh_obj(scene, name, bm, loc=loc, rot=rot, mat=mat, smooth=True)


def add_sphere(scene, name, loc, radius, scale=(1, 1, 1), mat=None):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=radius)
    return _add_bmesh_obj(scene, name, bm, loc=loc, scale=scale, mat=mat, smooth=True)


def _set_bsdf_base_color(mat, rgba, roughness=None, sheen=None, sss=None):
    """Set Base Color cleanly on Principled BSDF(s) while preserving bump/normal/roughness maps."""
    if not mat or not mat.node_tree:
        return
    nt = mat.node_tree
    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED":
            bc = n.inputs.get("Base Color")
            if bc:
                for lk in list(bc.links):
                    nt.links.remove(lk)
                bc.default_value = (*rgba, 1.0)
            if roughness is not None and "Roughness" in n.inputs and not n.inputs["Roughness"].is_linked:
                n.inputs["Roughness"].default_value = roughness
            if sheen is not None and "Sheen Weight" in n.inputs:
                n.inputs["Sheen Weight"].default_value = sheen
            if sss is not None and "Subsurface Weight" in n.inputs:
                n.inputs["Subsurface Weight"].default_value = sss


def _insert_hsv_before_bsdf(mat, hue=0.5, sat=1.0, val=1.0):
    """Insert a Hue/Saturation/Value node right before Principled BSDF Base Color link."""
    if not mat or not mat.node_tree:
        return
    nt = mat.node_tree
    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED":
            bc = n.inputs.get("Base Color")
            if bc and bc.is_linked:
                src_socket = bc.links[0].from_socket
                for lk in list(bc.links):
                    nt.links.remove(lk)
                hsv = nt.nodes.new("ShaderNodeHueSaturation")
                hsv.inputs["Hue"].default_value = hue
                hsv.inputs["Saturation"].default_value = sat
                hsv.inputs["Value"].default_value = val
                nt.links.new(src_socket, hsv.inputs["Color"])
                nt.links.new(hsv.outputs["Color"], bc)


# ---------------------------------------------------------------------------
# Vector-Safe Arm Posing (Works identically on Rain and Snow regardless of roll!)
# ---------------------------------------------------------------------------

def rotate_bone_toward(pb, target_arm_dir, angle_deg):
    """Rotate a PoseBone around the cross product of its rest direction and target_arm_dir."""
    u = (pb.bone.tail_local - pb.bone.head_local).normalized()
    axis_arm = u.cross(target_arm_dir)
    if axis_arm.length < 1e-5:
        return
    axis_arm.normalize()
    axis_local = (pb.bone.matrix_local.to_3x3().inverted() @ axis_arm).normalized()
    pb.lock_rotation = (False, False, False)
    pb.lock_rotation_w = False
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Quaternion(axis_local, math.radians(angle_deg))


def translate_bone_world_delta(pb, delta_arm):
    """Set a PoseBone local location equivalent to translating it by delta_arm in armature space."""
    pb.lock_location = (False, False, False)
    pb.location = pb.bone.matrix_local.to_3x3().inverted() @ Vector(delta_arm)


def _find_first_bone(arm_obj, candidates):
    for name in candidates:
        pb = arm_obj.pose.bones.get(name)
        if pb is not None:
            return pb
    return None


def _measure_arm_wrist_z(arm_obj, is_snow=False):
    bpy.context.view_layer.update()
    cands = ("DEF-Forearm_2.L", "DEF-Forearm_1.L", "DEF-Forearm.L", "Hand.L", "Forearm.L") if is_snow else ("DEF-Forearm2.L", "FK-Hand.L", "FK-Forearm.L")
    pb = _find_first_bone(arm_obj, cands)
    if pb is None:
        return 0.0
    return (arm_obj.matrix_world @ pb.tail).z


def _set_arm_ik_mode(arm_obj, is_snow, ik_val):
    target_keys = ("ik_left_upperarm", "ik_right_upperarm") if is_snow else ("ik_arm_left", "ik_arm_right")
    for pb in arm_obj.pose.bones:
        for k in target_keys:
            if k in pb:
                cur = pb[k]
                if isinstance(cur, bool):
                    pb[k] = bool(ik_val)
                elif isinstance(cur, int):
                    pb[k] = int(round(ik_val))
                else:
                    pb[k] = float(ik_val)
    arm_obj.update_tag()


def pose_character_relaxed(arm_obj, is_snow=False, head_yaw_deg=6.0, head_pitch_deg=2.0, arm_down_deg=66.0):
    if not arm_obj:
        return
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None

    down = Vector((0.0, 0.0, -1.0))
    front = Vector((0.0, -1.0, 0.0))

    # 1) Try clean FK arm lowering first
    _set_arm_ik_mode(arm_obj, is_snow, 0.0)
    if is_snow:
        upper_cands = [
            ("FK-UpperArm.L", "FK-Upperarm.L", "UpperArm.L"),
            ("FK-UpperArm.R", "FK-Upperarm.R", "UpperArm.R"),
        ]
        fore_cands = [
            ("FK-Forearm.L", "FK-ForeArm.L", "Forearm.L"),
            ("FK-Forearm.R", "FK-ForeArm.R", "Forearm.R"),
        ]
        head_name = "Head"
        chest_name = "FK-Chest"
    else:
        upper_cands = [("FK-Upperarm.L",), ("FK-Upperarm.R",)]
        fore_cands = [("FK-Forearm.L",), ("FK-Forearm.R",)]
        head_name = "FK-Head"
        chest_name = "MSTR-Chest"

    for cands in upper_cands:
        pb = _find_first_bone(arm_obj, cands)
        if pb is not None:
            rotate_bone_toward(pb, down, arm_down_deg)
    for cands in fore_cands:
        pb = _find_first_bone(arm_obj, cands)
        if pb is not None:
            rotate_bone_toward(pb, front, 18.0)

    wrist_z = _measure_arm_wrist_z(arm_obj, is_snow=is_snow)
    print(f"  [Pose] {arm_obj.name} FK wrist_z={wrist_z:.3f}", flush=True)

    # 2) Self-heal: if Snow's arms stayed near T-pose (> 1.18m), drive IK hand targets straight down!
    if is_snow and wrist_z > 1.18:
        print(f"  [Pose] {arm_obj.name} FK wrist still high ({wrist_z:.3f}m) -> switching to IK arm relaxation!", flush=True)
        _set_arm_ik_mode(arm_obj, True, 1.0)
        for side, sx in (("L", -1.0), ("R", 1.0)):
            ik_pb = _find_first_bone(arm_obj, (
                f"IK-Hand.{side}", f"IK-Hand_Loc.{side}", f"IK-UpperArm.{side}",
                f"IK-Wrist.{side}", f"IK-Forearm.{side}",
            ))
            if ik_pb is None:
                for cand in arm_obj.pose.bones:
                    cl = cand.name.lower()
                    if cl.endswith(f".{side.lower()}") and "ik" in cl and ("hand" in cl or "wrist" in cl) and not any(cl.startswith(p) for p in ("p-", "dsp-", "mch-", "org-", "def-", "str-")):
                        ik_pb = cand
                        break
            if ik_pb is not None:
                # Move IK hand target inward & down to relaxed hip height
                translate_bone_world_delta(ik_pb, Vector((sx * 0.44, -0.08, -0.54)))
                print(f"    -> Moved IK bone {ik_pb.name} down to hip", flush=True)
            else:
                # Fallback: check ALL bones matching UpperArm to find unconstrained driver
                for cand in arm_obj.pose.bones:
                    if cand.name.endswith(f".{side}") and "upperarm" in cand.name.lower() and not cand.name.startswith(("DEF-", "STR-", "MCH-", "ORG-", "ROOT-", "IK-")):
                        rotate_bone_toward(cand, down, arm_down_deg)
        wrist_z2 = _measure_arm_wrist_z(arm_obj, is_snow=True)
        print(f"  [Pose] {arm_obj.name} verified wrist_z={wrist_z2:.3f}", flush=True)

    hb = arm_obj.pose.bones.get(head_name)
    if hb is not None:
        hb.rotation_mode = "XYZ"
        hb.rotation_euler = Euler((math.radians(head_pitch_deg), math.radians(head_yaw_deg), 0.0), "XYZ")

    cb = arm_obj.pose.bones.get(chest_name)
    if cb is not None:
        cb.rotation_mode = "XYZ"
        cb.rotation_euler = Euler((0.0, 0.0, math.radians(-head_yaw_deg * 0.35)), "XYZ")


def parent_to_bone_keep_world(obj, rig, bone_name):
    """Parent obj to a rig PoseBone while preserving its exact world transform (accounting for Blender bone-tail origin)."""
    pb = rig.pose.bones.get(bone_name)
    if pb is None:
        return
    bpy.context.view_layer.update()
    saved_world = obj.matrix_world.copy()
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone_tail_mat = rig.matrix_world @ pb.matrix @ Matrix.Translation((0.0, pb.length, 0.0))
    obj.matrix_parent_inverse = bone_tail_mat.inverted()
    obj.matrix_world = saved_world


def set_collection_visibility(scene, col_name, visible):
    """Toggle collection visibility across Blender data AND every view layer's LayerCollection.exclude."""
    col = bpy.data.collections.get(col_name)
    if col is not None:
        col.hide_render = not visible
        col.hide_viewport = not visible
        for o in col.all_objects:
            o.hide_render = not visible
            o.hide_viewport = not visible

    def _walk_lc(lc):
        if lc.collection.name == col_name:
            lc.exclude = not visible
            lc.hide_viewport = not visible
        for child in lc.children:
            _walk_lc(child)

    for vl in scene.view_layers:
        _walk_lc(vl.layer_collection)


def _node_tree_has_missing_image(nt, seen=None):
    if not nt:
        return False
    if seen is None:
        seen = set()
    if nt in seen:
        return False
    seen.add(nt)
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image and n.image.packed_file is None:
            fp = bpy.path.abspath(n.image.filepath)
            if not fp or not os.path.exists(fp):
                return True
        elif n.type == "GROUP" and getattr(n, "node_tree", None):
            if _node_tree_has_missing_image(n.node_tree, seen):
                return True
    return False


# ---------------------------------------------------------------------------
# RESTYLE 1: RAIN -> ZOEY
# ---------------------------------------------------------------------------

def restyle_rain_to_zoey(scene):
    print("=== Restyling RAIN -> ZOEY ===", flush=True)
    rig = bpy.data.objects.get("RIG-rain")
    if rig:
        pc = rig.pose.bones.get("Properties_Character_Rain")
        if pc is not None:
            if "Scarf" in pc:
                pc["Scarf"] = False
            if "Quality" in pc:
                pc["Quality"] = 2

    # Hide Rain's scarf completely
    scarf = bpy.data.objects.get("GEO-rain-scarf")
    if scarf:
        scarf.hide_render = True
        scarf.hide_viewport = True

    # 1) Zoey True Pastel Lilac-Lavender T-shirt (calibrated linear RGB for AgX evening lighting!)
    _set_bsdf_base_color(bpy.data.materials.get("MAT-rain.top"), (0.26, 0.14, 0.50), sheen=0.65)

    # 2) Zoey Rich Forest-Green Home Joggers (calibrated linear RGB for AgX!)
    _set_bsdf_base_color(bpy.data.materials.get("MAT-rain.jeans"), (0.014, 0.11, 0.052), sheen=0.55)

    # 3) Zoey Clean Off-White Home Socks / Slippers (replaces orange sneakers!)
    for mname in ("MAT-rain.shoes", "MAT-rain.laces", "MAT-rain.socks", "MAT-rain.metal"):
        _set_bsdf_base_color(bpy.data.materials.get(mname), (0.78, 0.78, 0.80), roughness=0.78, sheen=0.35)

    # 4) Zoey Warm Chestnut-Auburn Hair + Pastel Lavender Hairband
    _insert_hsv_before_bsdf(bpy.data.materials.get("MAT-rain.hair"), hue=0.47, sat=1.55, val=1.85)
    _insert_hsv_before_bsdf(bpy.data.materials.get("MAT-rain.eyebrows"), hue=0.47, sat=1.35, val=1.40)
    _set_bsdf_base_color(bpy.data.materials.get("MAT-rain.hairband"), (0.32, 0.18, 0.58), roughness=0.55, sheen=0.4)

    # 5) Zoey Vibrant Emerald-Green Pixar Eyes (hue=0.31 shifts cyan-blue 200deg -> emerald green 130deg; white sclera stays white!)
    for ename in ("MAT-rain.eyes", "MAT-rain.eyes.viewport_blue"):
        _insert_hsv_before_bsdf(bpy.data.materials.get(ename), hue=0.31, sat=1.25, val=0.96)

    # 6) Warm Pixar SSS polish on Zoey's skin & hands
    for mname in ("MAT-rain.body", "MAT-rain.hands"):
        m_body = bpy.data.materials.get(mname)
        if m_body and m_body.node_tree:
            for n in m_body.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    if "Subsurface Weight" in n.inputs:
                        n.inputs["Subsurface Weight"].default_value = 0.28
                    if "Sheen Weight" in n.inputs:
                        n.inputs["Sheen Weight"].default_value = 0.14

    # 7) Add Zoey's Snug Gold Drop Earrings + Signature Yellow Pencil in Ponytail (parented to head bone BEFORE posing!)
    bpy.context.view_layer.update()
    head_obj = bpy.data.objects.get("GEO-rain-head")
    ch_col = bpy.data.collections.get("CH-rain") or scene.collection
    bname = next((b for b in ("DEF-Head", "FK-Head", "Head") if rig and b in rig.pose.bones), None)

    def _attach_to_zoey_head(obj):
        if obj.name in scene.collection.objects and ch_col != scene.collection:
            scene.collection.objects.unlink(obj)
            ch_col.objects.link(obj)
        if rig and bname:
            parent_to_bone_keep_world(obj, rig, bname)

    if head_obj and rig:
        mat_gold = make_pbr_material("MAT-zoey.gold_earring", (0.95, 0.72, 0.22), roughness=0.18, metallic=0.95, coat=0.6)
        deps = bpy.context.evaluated_depsgraph_get()
        ev = head_obj.evaluated_get(deps)
        pts = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
        min_x = min(p.x for p in pts)
        max_x = max(p.x for p in pts)
        mid_y = sum(p.y for p in pts) / len(pts)
        ear_z = min(p.z for p in pts) + (max(p.z for p in pts) - min(p.z for p in pts)) * 0.37
        for side, ex in (("L", max_x - 0.023), ("R", min_x + 0.023)):
            ear = add_sphere(scene, f"GEO-zoey-earring.{side}", (ex, mid_y + 0.012, ear_z), 0.010, scale=(0.45, 1.0, 1.15), mat=mat_gold)
            _attach_to_zoey_head(ear)

        # Signature yellow wooden pencil tucked diagonally through her high hairband/bun
        hb_obj = bpy.data.objects.get("GEO-rain-hairband")
        if hb_obj:
            ev_hb = hb_obj.evaluated_get(deps)
            hb_pts = [ev_hb.matrix_world @ Vector(c) for c in ev_hb.bound_box]
            pc_loc = Vector((
                sum(p.x for p in hb_pts) / len(hb_pts),
                sum(p.y for p in hb_pts) / len(hb_pts) - 0.015,
                max(p.z for p in hb_pts) + 0.018,
            ))
        else:
            pc_loc = Vector((0.0, 0.06, max(p.z for p in pts) + 0.01))

        mat_pyellow = make_pbr_material("MAT-zoey.pencil_yellow", (0.88, 0.56, 0.03), roughness=0.35, coat=0.35)
        mat_pwood = make_pbr_material("MAT-zoey.pencil_wood", (0.72, 0.50, 0.28), roughness=0.65)
        mat_peraser = make_pbr_material("MAT-zoey.pencil_eraser", (0.82, 0.30, 0.36), roughness=0.75)
        mat_pmetal = make_pbr_material("MAT-zoey.pencil_ferrule", (0.82, 0.84, 0.86), roughness=0.2, metallic=0.92)

        p_dir = Vector((0.92, 0.14, 0.36)).normalized()
        p_rot = p_dir.to_track_quat("Z", "Y").to_euler()
        shaft = add_cylinder(scene, "GEO-zoey-pencil_shaft", pc_loc, radius=0.0055, depth=0.145, rot=p_rot, segs=6, mat=mat_pyellow)
        tip = add_cone(scene, "GEO-zoey-pencil_tip", pc_loc - p_dir * 0.086, r1=0.0008, r2=0.0055, depth=0.028, rot=p_rot, segs=12, mat=mat_pwood)
        ferr = add_cylinder(scene, "GEO-zoey-pencil_ferrule", pc_loc + p_dir * 0.078, radius=0.0058, depth=0.014, rot=p_rot, segs=12, mat=mat_pmetal)
        eras = add_cylinder(scene, "GEO-zoey-pencil_eraser", pc_loc + p_dir * 0.090, radius=0.0056, depth=0.012, rot=p_rot, segs=12, mat=mat_peraser)
        for part in (shaft, tip, ferr, eras):
            _attach_to_zoey_head(part)

    pose_character_relaxed(rig, is_snow=False, head_yaw_deg=6.0, head_pitch_deg=2.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    return rig


# ---------------------------------------------------------------------------
# RESTYLE 2: SNOW -> MAX (Eliminate ALL missing/magenta PNGs + Add Towel & Right-Wrist Watch!)
# ---------------------------------------------------------------------------

def _build_max_skin_material(mat):
    """Rich procedural Pixar SSS skin with warm undertones & subtle ginger freckles (calibrated linear RGB for AgX!)."""
    nt = _enable_nodes(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.50, 0.24, 0.145, 1.0)  # healthy warm peach Pixar skin (AgX linear)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.50, 0.24, 0.145, 1.0)
    e2 = ramp.color_ramp.elements.new(0.83)
    e2.color = (0.28, 0.10, 0.045, 1.0)                            # natural warm ginger freckles

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.43
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.28
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.010
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.20)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.14

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def _build_max_hair_material(mat):
    """Vibrant fiery ginger/copper Pixar hair shader (rich AgX linear RGB)."""
    nt = _enable_nodes(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 45.0
    noise.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.14, 0.022, 0.003, 1.0)  # deep copper root
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.42, 0.085, 0.008, 1.0)  # vivid fiery Pixar ginger

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.10
    bump.inputs["Distance"].default_value = 0.005

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = 0.34
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.48
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.20
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def _build_max_eye_uv_material(mat):
    """Procedural glossy Pixar eye texture on UV sphere (backup if snow-eyes-render is active)."""
    nt = _enable_nodes(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    dist = nt.nodes.new("ShaderNodeVectorMath")
    dist.operation = "DISTANCE"
    dist.inputs[1].default_value = (0.5, 0.5, 0.0)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e_start = ramp.color_ramp.elements[0]
    e_end = ramp.color_ramp.elements[1]
    e_start.position = 0.09
    e_start.color = (0.005, 0.005, 0.005, 1.0)                      # pupil
    e_end.position = 0.24
    e_end.color = (0.90, 0.88, 0.85, 1.0)                           # warm sclera white
    e_iris = ramp.color_ramp.elements.new(0.11)
    e_iris.color = (0.095, 0.035, 0.008, 1.0)                       # deep warm chestnut iris
    e_ring = ramp.color_ramp.elements.new(0.22)
    e_ring.color = (0.035, 0.012, 0.005, 1.0)                       # dark limbal ring

    nt.links.new(tc.outputs["UV"], dist.inputs[0])
    nt.links.new(dist.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.04
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.01
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def _build_striped_towel_material():
    """Cream cotton kitchen towel with Max's signature double terracotta-red stripes."""
    mat = bpy.data.materials.new("MAT-max.kitchen_towel")
    nt = _enable_nodes(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    e_start = ramp.color_ramp.elements[0]
    e_end = ramp.color_ramp.elements[1]
    e_start.position = 0.0
    e_start.color = (0.80, 0.77, 0.71, 1.0)                         # natural woven cream cotton
    e_end.position = 0.18
    e_end.color = (0.80, 0.77, 0.71, 1.0)
    e1 = ramp.color_ramp.elements.new(0.08)
    e1.color = (0.52, 0.08, 0.06, 1.0)                              # deep terracotta-red stripe 1
    e2 = ramp.color_ramp.elements.new(0.115)
    e2.color = (0.80, 0.77, 0.71, 1.0)
    e3 = ramp.color_ramp.elements.new(0.145)
    e3.color = (0.52, 0.08, 0.06, 1.0)                              # deep terracotta-red stripe 2

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 140.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = 0.88
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.7
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_draped_towel_mesh(scene, name, shoulder_loc, mat):
    """Build a clean curved 3D dish towel draped smoothly over Max's right shoulder."""
    bm = bmesh.new()
    nx, ny = 8, 22
    width = 0.115
    length_front = 0.24
    length_back = 0.20
    arch_r = 0.055
    verts_grid = []
    for j in range(ny):
        t = j / (ny - 1)
        if t < 0.38:
            u = (0.38 - t) / 0.38
            y = -arch_r - 0.015 * math.sin(u * math.pi)
            z = -u * length_front
        elif t <= 0.62:
            ang = ((t - 0.38) / 0.24) * math.pi
            y = -math.cos(ang) * arch_r
            z = math.sin(ang) * arch_r * 0.72
        else:
            u = (t - 0.62) / 0.38
            y = arch_r + 0.012 * math.sin(u * math.pi)
            z = -u * length_back
        row = []
        for i in range(nx):
            s = (i / (nx - 1) - 0.5) * width
            fold = 0.004 * math.sin((i / (nx - 1)) * math.pi * 3.0)
            row.append(bm.verts.new((s, y + fold, z)))
        verts_grid.append(row)

    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((
                verts_grid[j][i], verts_grid[j][i + 1],
                verts_grid[j + 1][i + 1], verts_grid[j + 1][i],
            ))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    obj = _add_bmesh_obj(scene, name, bm, loc=shoulder_loc, mat=mat, smooth=True)
    mod_sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    mod_sol.thickness = 0.008
    mod_sub = obj.modifiers.new("Subsurf", "SUBSURF")
    mod_sub.levels = 1
    mod_sub.render_levels = 2
    return obj


def restyle_snow_to_max(scene):
    print("=== Restyling SNOW -> MAX ===", flush=True)
    rig = bpy.data.objects.get("RIG-Snow")
    if rig:
        pc = rig.pose.bones.get("Properties_Character_Snow")
        if pc is not None and "Quality" in pc:
            pc["Quality"] = 2

    # 1) Replace ALL missing-PNG materials on Snow with clean procedural Pixar shaders
    for mname in ("snow.skin", "snow.skin_darker", "snow.skin_lower_lip", "snow.skin_upper_lip"):
        m = bpy.data.materials.get(mname)
        if m:
            _build_max_skin_material(m)
            if "lip" in mname:
                for n in m.node_tree.nodes:
                    if n.type == "VALTORGB":
                        for el in n.color_ramp.elements:
                            el.color = (0.44, 0.16, 0.12, 1.0)

    if bpy.data.materials.get("snow.hair"):
        _build_max_hair_material(bpy.data.materials["snow.hair"])

    # Clean procedural tongue (replaces group nodes that may hide missing PNGs)
    if bpy.data.materials.get("snow.tongue"):
        make_pbr_material("snow.tongue", (0.48, 0.12, 0.10), roughness=0.25, coat=0.65, sss=0.35)

    # Max Warm Cream/Beige T-shirt, Deep Navy Joggers, Clean Off-White Home Socks
    mat_shirt = make_pbr_material("snow.shirt", (0.58, 0.51, 0.38), roughness=0.86, sheen=0.65, noise_bump=0.08, noise_scale=120.0)
    mat_pants = make_pbr_material("snow.pants", (0.018, 0.032, 0.085), roughness=0.85, sheen=0.55, noise_bump=0.07, noise_scale=100.0)
    mat_shoe = make_pbr_material("snow.shoe", (0.78, 0.78, 0.80), roughness=0.78, sheen=0.35)

    # Max Glossy Pixar Deep Warm Chestnut Eyes (un-exclude snow-eyes-viewport in EVERY view layer!)
    if bpy.data.materials.get("snow.eyes"):
        _build_max_eye_uv_material(bpy.data.materials["snow.eyes"])
    make_pbr_material("snow.eyes_iris", (0.09, 0.032, 0.008), roughness=0.04, coat=1.0)
    make_pbr_material("snow.eyes_pupil", (0.003, 0.003, 0.003), roughness=0.02, coat=1.0)
    make_pbr_material("snow.eyes_white", (0.90, 0.88, 0.85), roughness=0.08, coat=0.8)

    col_vp = bpy.data.collections.get("snow-eyes-viewport")
    if col_vp and len(col_vp.all_objects) > 0:
        set_collection_visibility(scene, "snow-eyes-viewport", True)
        set_collection_visibility(scene, "snow-eyes-render", False)
        print(f"  [Snow Eyes] Activated snow-eyes-viewport ({len(col_vp.all_objects)} objs) across all view layers!", flush=True)

    obj_mat_map = {
        "GEO-snow-body": bpy.data.materials.get("snow.skin"),
        "GEO-snow-head": bpy.data.materials.get("snow.skin"),
        "GEO-snow-shirt": mat_shirt,
        "GEO-snow-pants": mat_pants,
        "GEO-snow-shoes_base": mat_shoe,
        "GEO-snow-shoes_bottom": mat_shoe,
        "GEO-snow-shoes_parts": mat_shoe,
    }
    for oname, target_mat in obj_mat_map.items():
        obj = bpy.data.objects.get(oname)
        if obj and target_mat:
            if len(obj.material_slots) == 0:
                obj.data.materials.append(target_mat)
            else:
                for slot in obj.material_slots:
                    if slot.material is None:
                        slot.material = target_mat
            mats_dbg = [s.material.name if s.material else None for s in obj.material_slots]
            print(f"  [Snow Slot] {oname}: {mats_dbg}", flush=True)

    # Final recursive nuclear sweep: eliminate ANY leftover missing external TEX_IMAGE (even inside node groups!)
    for m in bpy.data.materials:
        if m.node_tree and _node_tree_has_missing_image(m.node_tree):
            print(f"  [Sweep] Replacing missing image texture in material {m.name}", flush=True)
            make_pbr_material(m.name, (0.52, 0.35, 0.25), roughness=0.55)

    # 2) Add Max's 3D Red-Striped Kitchen Dish Towel draped over his RIGHT shoulder (BEFORE posing!)
    bpy.context.view_layer.update()
    ch_col = bpy.data.collections.get("CH-snow") or scene.collection
    shirt_obj = bpy.data.objects.get("GEO-snow-shirt")
    if shirt_obj and rig:
        deps = bpy.context.evaluated_depsgraph_get()
        ev = shirt_obj.evaluated_get(deps)
        pts = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
        min_x = min(p.x for p in pts)
        mid_y = sum(p.y for p in pts) / len(pts)
        top_z = max(p.z for p in pts)
        sh_x = min_x * 0.54
        towel_mat = _build_striped_towel_material()
        towel = _build_draped_towel_mesh(scene, "GEO-max-kitchen_towel", (sh_x, mid_y + 0.005, top_z - 0.012), towel_mat)
        if towel.name in scene.collection.objects and ch_col != scene.collection:
            scene.collection.objects.unlink(towel)
            ch_col.objects.link(towel)
        chest_bone = next((b for b in ("DEF-Chest", "FK-Chest", "Chest") if b in rig.pose.bones), None)
        if chest_bone:
            parent_to_bone_keep_world(towel, rig, chest_bone)

    # 3) Add Max's LOCKED Black Wristwatch on his RIGHT wrist (parented to DEF-Forearm_2.R BEFORE arm lowers!)
    if rig:
        wrist_bone = next((b for b in ("DEF-Forearm_2.R", "DEF-Forearm.R", "Forearm.R") if b in rig.pose.bones), None)
        if wrist_bone:
            pb = rig.pose.bones[wrist_bone]
            w_pos = rig.matrix_world @ pb.tail
            w_dir = ((rig.matrix_world @ pb.tail) - (rig.matrix_world @ pb.head)).normalized()
            mat_watch = make_pbr_material("MAT-max.black_watch", (0.02, 0.022, 0.028), roughness=0.28, metallic=0.4, coat=0.6)
            mat_face = make_pbr_material("MAT-max.watch_dial", (0.01, 0.012, 0.018), roughness=0.06, coat=1.0)
            rot_q = w_dir.to_track_quat("Z", "Y").to_euler()
            band = add_cylinder(scene, "GEO-max-watch_band", w_pos - w_dir * 0.028, radius=0.035, depth=0.024, rot=rot_q, mat=mat_watch)
            dial = add_cylinder(scene, "GEO-max-watch_dial", w_pos - w_dir * 0.028 + Vector((0, -0.027, 0.012)), radius=0.019, depth=0.009, rot=(math.radians(75), 0, 0), mat=mat_face)
            for part in (band, dial):
                if part.name in scene.collection.objects and ch_col != scene.collection:
                    scene.collection.objects.unlink(part)
                    ch_col.objects.link(part)
                parent_to_bone_keep_world(part, rig, wrist_bone)

    pose_character_relaxed(rig, is_snow=True, head_yaw_deg=-6.0, head_pitch_deg=2.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    return rig


# ---------------------------------------------------------------------------
# Cozy Pixar Evening Kitchen Set (100% Context-Free bmesh + UV Phone Screen)
# ---------------------------------------------------------------------------

def _make_phone_screen_material(phone_tex_path=""):
    mat = bpy.data.materials.get("K_PhoneGlow") or bpy.data.materials.new("K_PhoneGlow")
    nt = _enable_nodes(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.05, 0.12, 0.25, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.06
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.9

    if phone_tex_path and os.path.exists(phone_tex_path):
        img = bpy.data.images.load(phone_tex_path, check_existing=True)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.extension = "CLIP"
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if "Emission Color" in bsdf.inputs:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 2.4
    else:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (0.35, 0.68, 1.0, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 2.8

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_uv_plane(scene, name, loc, size_xy, rot=(0, 0, 0), mat=None):
    """Create a UV-mapped flat quad (ideal for phone screen texture)."""
    bm = bmesh.new()
    hx, hy = size_xy[0] * 0.5, size_xy[1] * 0.5
    v0 = bm.verts.new((-hx, -hy, 0.0))
    v1 = bm.verts.new((hx, -hy, 0.0))
    v2 = bm.verts.new((hx, hy, 0.0))
    v3 = bm.verts.new((-hx, hy, 0.0))
    face = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv
    return _add_bmesh_obj(scene, name, bm, loc=loc, rot=rot, mat=mat, smooth=False)


def build_evening_kitchen(scene, floor_z=0.0, phone_tex_path=""):
    world = bpy.data.worlds.new("PixarEveningKitchenWorld")
    scene.world = world
    nt = _enable_nodes(world)
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.012, 0.022, 0.055, 1.0)
    bg.inputs["Strength"].default_value = 0.12
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    for o in list(scene.objects):
        if o.type == "LIGHT":
            o.hide_render = True

    mat_wall = make_pbr_material("K_WallSage", (0.20, 0.30, 0.24), roughness=0.84)
    mat_tile = make_pbr_material("K_TileCream", (0.68, 0.64, 0.56), roughness=0.24, coat=0.40)
    mat_wood = make_pbr_material("K_WoodOak", (0.22, 0.11, 0.048), roughness=0.40, coat=0.22, noise_bump=0.05, noise_scale=35.0)
    mat_floor = make_pbr_material("K_FloorWood", (0.12, 0.07, 0.04), roughness=0.48, coat=0.12)
    mat_fridge = make_pbr_material("K_MintFridge", (0.24, 0.52, 0.48), roughness=0.18, coat=0.85)
    mat_chrome = make_pbr_material("K_Chrome", (0.80, 0.82, 0.85), roughness=0.16, metallic=0.95)
    mat_lamp = make_pbr_material("K_PendantGreen", (0.035, 0.16, 0.075), roughness=0.22, metallic=0.25, coat=0.6)
    mat_bulb = make_pbr_material("K_WarmBulb", (1.0, 0.78, 0.42), roughness=0.1, emission=(1.0, 0.72, 0.32), emission_strength=14.0)
    mat_sky = make_pbr_material("K_TwilightSky", (0.018, 0.055, 0.19), roughness=1.0, emission=(0.025, 0.075, 0.26), emission_strength=1.6)
    mat_phone = make_pbr_material("K_PhoneBody", (0.03, 0.032, 0.042), roughness=0.18, metallic=0.75)
    mat_screen = _make_phone_screen_material(phone_tex_path)

    add_box(scene, "K_Floor", (0.0, 0.4, floor_z - 0.05), (8.0, 6.0, 0.10), mat=mat_floor)
    add_box(scene, "K_BackWall", (0.0, 1.85, floor_z + 1.8), (7.5, 0.12, 3.8), mat=mat_wall)
    add_box(scene, "K_Backsplash", (0.0, 1.77, floor_z + 1.18), (6.0, 0.05, 0.56), mat=mat_tile)
    add_box(scene, "K_BackCounter", (0.0, 1.50, floor_z + 0.45), (5.2, 0.58, 0.90), bevel=0.02, mat=mat_wood)

    add_box(scene, "K_Fridge", (-1.05, 1.32, floor_z + 1.02), (0.74, 0.66, 2.04), bevel=0.06, mat=mat_fridge, smooth=True)
    add_box(scene, "K_FridgeHandle", (-0.78, 0.96, floor_z + 1.35), (0.03, 0.05, 0.34), bevel=0.008, mat=mat_chrome, smooth=True)
    for mname, mcol, mloc in [
        ("K_MagRed", (0.75, 0.09, 0.08), (-0.90, 0.985, floor_z + 1.66)),
        ("K_MagBlue", (0.08, 0.30, 0.78), (-1.18, 0.985, floor_z + 1.54)),
        ("K_MagGold", (0.88, 0.48, 0.04), (-0.86, 0.985, floor_z + 1.44)),
        ("K_MagMint", (0.78, 0.24, 0.44), (-1.10, 0.985, floor_z + 1.74)),
    ]:
        add_cylinder(scene, mname, mloc, radius=0.042, depth=0.018, rot=(math.radians(90), 0, 0),
                     mat=make_pbr_material(mname + "_Mat", mcol, roughness=0.14, coat=0.85))

    # Evening window (staggered Y depth on horizontal vs vertical bars eliminates corner Z-fighting!)
    add_box(scene, "K_WindowSky", (1.10, 1.78, floor_z + 1.72), (1.12, 0.04, 1.12), mat=mat_sky)
    for i, (wx, wy, wz, sx, sz) in enumerate([
        (1.10, 1.732, floor_z + 2.28, 1.22, 0.07),
        (1.10, 1.732, floor_z + 1.16, 1.22, 0.07),
        (0.54, 1.725, floor_z + 1.72, 0.07, 1.18),
        (1.66, 1.725, floor_z + 1.72, 0.07, 1.18),
        (1.10, 1.725, floor_z + 1.72, 0.045, 1.12),
        (1.10, 1.732, floor_z + 1.72, 1.12, 0.045),
    ]):
        add_box(scene, f"K_WinFrame_{i}", (wx, wy, wz), (sx, 0.055, sz), mat=mat_wood)

    add_box(scene, "K_Island", (0.0, -0.92, floor_z + 0.41), (1.90, 0.58, 0.82), bevel=0.025, mat=mat_wood, smooth=True)
    phone_body = add_box(scene, "K_Phone", (0.0, -0.74, floor_z + 0.828), (0.080, 0.160, 0.010), rot=(0, 0, math.radians(14)), bevel=0.004, mat=mat_phone, smooth=True)
    phone_screen = _add_uv_plane(scene, "K_PhoneScreen", (0.0, -0.74, floor_z + 0.8345), (0.070, 0.146), rot=(0, 0, math.radians(14)), mat=mat_screen)
    phone_screen.parent = phone_body
    phone_screen.matrix_parent_inverse = Matrix.Identity(4)
    phone_screen.location = Vector((0.0, 0.0, 0.0062))
    phone_screen.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")

    add_cone(scene, "K_PendantShade", (0.0, -0.22, floor_z + 2.40), r1=0.30, r2=0.055, depth=0.20, mat=mat_lamp)
    add_sphere(scene, "K_PendantBulb", (0.0, -0.22, floor_z + 2.31), radius=0.065, mat=mat_bulb)

    # Cozy Pixar evening lighting: warm golden pendant key + deep twilight blue window rim + eye sparkle
    target_pt = Vector((0.0, 0.0, floor_z + 1.38))
    for lname, loc, energy, lsize, col in [
        ("K_KeyWarm", (-0.35, -1.30, floor_z + 2.22), 115.0, 1.1, (1.0, 0.76, 0.46)),
        ("K_FillSoft", (1.45, -1.40, floor_z + 1.55), 22.0, 2.2, (0.68, 0.80, 1.0)),
        ("K_RimMoon", (1.25, 1.45, floor_z + 2.10), 105.0, 1.1, (0.28, 0.56, 1.0)),
        ("K_RimWarm", (-1.20, 1.05, floor_z + 1.95), 48.0, 1.2, (1.0, 0.74, 0.40)),
        ("K_EyeCatch", (0.0, -1.45, floor_z + 1.62), 16.0, 0.18, (1.0, 0.94, 0.84)),
    ]:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = lsize
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        lo.location = Vector(loc)
        lo.rotation_euler = (target_pt - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    return phone_body


def make_camera(scene, name, loc, target_pt, lens=72.0, fstop=2.2):
    target_empty = bpy.data.objects.new(name + "_Focus", None)
    target_empty.location = Vector(target_pt)
    scene.collection.objects.link(target_empty)

    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.focus_object = target_empty
    cd.dof.aperture_fstop = fstop
    co = bpy.data.objects.new(name, cd)
    co.location = Vector(loc)
    co.rotation_euler = (Vector(target_pt) - co.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(co)
    return co


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    scene = bpy.context.scene
    is_gpu = configure_cycles(scene, cpu_samples=20, gpu_samples=44)

    if args.mode == "zoey":
        restyle_rain_to_zoey(scene)
        zoey_blend = os.path.join(args.out_dir, "zoey_pixar.blend")
        bpy.ops.wm.save_as_mainfile(filepath=zoey_blend)
        print(f"  💾 Saved reusable Zoey rig -> {zoey_blend}", flush=True)
        if not args.skip_render:
            build_evening_kitchen(scene, floor_z=0.0, phone_tex_path=args.phone_tex)
            cam = make_camera(scene, "CamZoey", loc=(0.22, -1.35, 1.43), target_pt=(0.0, 0.0, 1.40), lens=72.0, fstop=2.0)
            scene.camera = cam
            scene.render.resolution_x = 800 if is_gpu else 560
            scene.render.resolution_y = 1000 if is_gpu else 700
            out_img = os.path.join(args.out_dir, "ZOEY_KITCHEN_CLOSEUP.png")
            scene.render.filepath = out_img
            print(f"  🎬 Rendering Zoey close-up in evening kitchen -> {out_img}...", flush=True)
            bpy.ops.render.render(write_still=True)

    elif args.mode == "max":
        restyle_snow_to_max(scene)
        max_blend = os.path.join(args.out_dir, "max_pixar.blend")
        bpy.ops.wm.save_as_mainfile(filepath=max_blend)
        print(f"  💾 Saved reusable Max rig -> {max_blend}", flush=True)
        if not args.skip_render:
            build_evening_kitchen(scene, floor_z=0.0, phone_tex_path=args.phone_tex)
            cam = make_camera(scene, "CamMax", loc=(-0.24, -1.48, 1.56), target_pt=(0.0, 0.0, 1.52), lens=70.0, fstop=2.0)
            scene.camera = cam
            scene.render.resolution_x = 800 if is_gpu else 560
            scene.render.resolution_y = 1000 if is_gpu else 700
            out_img = os.path.join(args.out_dir, "MAX_KITCHEN_CLOSEUP.png")
            scene.render.filepath = out_img
            print(f"  🎬 Rendering Max close-up in evening kitchen -> {out_img}...", flush=True)
            bpy.ops.render.render(write_still=True)

    elif args.mode == "twoshot":
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

        zoey_blend = os.path.join(args.out_dir, "zoey_pixar.blend")
        max_blend = os.path.join(args.out_dir, "max_pixar.blend")

        def append_character(blend_path, col_name, shift_loc, rot_z_deg, scale_val=1.0):
            with bpy.data.libraries.load(blend_path, link=False) as (data_from, data_to):
                if col_name in data_from.collections:
                    data_to.collections = [col_name]
                else:
                    data_to.collections = [data_from.collections[0]]
            col = data_to.collections[0]
            scene.collection.children.link(col)
            root = bpy.data.objects.new(f"ROOT_{col_name}", None)
            root.location = Vector(shift_loc)
            root.rotation_euler = Euler((0.0, 0.0, math.radians(rot_z_deg)), "XYZ")
            root.scale = Vector((scale_val, scale_val, scale_val))
            scene.collection.objects.link(root)
            for o in col.all_objects:
                if o.parent is None:
                    o.parent = root
            return col, root

        # Characters face -Y: +rot_z turns slightly right (+X, toward Max), -rot_z turns slightly left (-X, toward Zoey)
        append_character(zoey_blend, "CH-rain", shift_loc=(-0.36, 0.14, 0.0), rot_z_deg=15.0, scale_val=1.0)
        append_character(max_blend, "CH-snow", shift_loc=(0.36, 0.18, 0.0), rot_z_deg=-15.0, scale_val=0.96)

        set_collection_visibility(scene, "snow-eyes-viewport", True)
        set_collection_visibility(scene, "snow-eyes-render", False)
        for hide_col in ("rain-rig-widgets", "rain-rig-helpers", "snow.rig.widgets", "snow.rig.helpers"):
            set_collection_visibility(scene, hide_col, False)

        for o in scene.objects:
            ln = o.name.lower()
            if any(k in ln for k in ("scarf", "wgt", "widget")):
                o.hide_render = True
                o.hide_viewport = True

        pose_character_relaxed(bpy.data.objects.get("RIG-rain"), is_snow=False, head_yaw_deg=10.0, head_pitch_deg=1.0)
        pose_character_relaxed(bpy.data.objects.get("RIG-Snow"), is_snow=True, head_yaw_deg=-10.0, head_pitch_deg=1.0)

        build_evening_kitchen(scene, floor_z=0.0, phone_tex_path=args.phone_tex)
        scene.frame_set(1)
        bpy.context.view_layer.update()

        if not args.skip_render:
            cam = make_camera(scene, "CamTwoShot", loc=(0.0, -2.55, 1.42), target_pt=(0.0, 0.05, 1.28), lens=44.0, fstop=2.8)
            scene.camera = cam
            scene.render.resolution_x = 900 if is_gpu else 640
            scene.render.resolution_y = 1125 if is_gpu else 800
            out_img = os.path.join(args.out_dir, "ZOEY_MAX_TWOSHOT.png")
            scene.render.filepath = out_img
            print(f"  🎬 Rendering Zoey & Max Two-Shot in evening kitchen -> {out_img}...", flush=True)
            bpy.ops.render.render(write_still=True)

    print(f"✅ Finished mode={args.mode}!", flush=True)


if __name__ == "__main__":
    main()
