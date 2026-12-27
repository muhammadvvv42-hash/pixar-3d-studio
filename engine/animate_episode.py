"""Render a multi-shot Pixar 3D animated vertical episode with Rhubarb Lip Sync in Blender 5.2 LTS.

100% immune to Blender 5.x Slotted Actions / FCurve API changes by evaluating procedural
acting, lip-sync, blinks, eye-aim, breathing, camera cuts, and phone vibration cleanly
per frame while keeping Cycles `use_persistent_data = True` for maximum GPU/CPU speed.

Usage:
  blender -b --factory-startup --enable-autoexec --python-exit-code 1 \
      -P engine/animate_episode.py -- \
      --rigs-dir /content/rigs_studio \
      --rhubarb-json /content/episode/lipsync.json \
      --phone-tex /content/episode/phone_screen.png \
      --frames-dir /content/episode/frames \
      --meta-out /content/episode/render_meta.json
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Euler, Quaternion, Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from restyle_cast import (
    build_evening_kitchen,
    configure_cycles,
    pose_character_relaxed,
    rotate_bone_toward,
    set_collection_visibility,
    translate_bone_world_delta,
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--rigs-dir", required=True)
    p.add_argument("--rhubarb-json", required=True)
    p.add_argument("--phone-tex", default="")
    p.add_argument("--frames-dir", required=True)
    p.add_argument("--meta-out", required=True)
    p.add_argument("--force-cpu-fast", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Rhubarb Phoneme -> CloudRig Lip-Sync Table (Jaw Deg, Corner Wide, Pucker, Lip Open)
# ---------------------------------------------------------------------------

PHONEME_TABLE = {
    "X": (0.0, 0.000, 0.000, 0.000),
    "A": (1.2, -0.001, 0.002, -0.002),
    "B": (6.8, 0.004, 0.000, 0.002),
    "C": (13.5, 0.008, 0.000, 0.004),
    "D": (21.5, 0.003, 0.000, 0.006),
    "E": (14.0, -0.005, 0.007, 0.003),
    "F": (6.5, -0.009, 0.011, 0.002),
    "G": (4.5, 0.002, 0.003, 0.001),
    "H": (10.5, 0.003, 0.000, 0.003),
}


def sample_rhubarb_smooth(cues, t, blend_sec=0.045):
    """Sample smooth blended (jaw_deg, wide, pucker, lip_open) at time t seconds."""
    if not cues:
        return (0.0, 0.0, 0.0, 0.0)

    idx = 0
    for i, c in enumerate(cues):
        if c["start"] <= t <= c["end"]:
            idx = i
            break
        if c["start"] > t:
            idx = max(0, i - 1)
            break
    else:
        idx = len(cues) - 1

    cur = cues[idx]
    v_cur = PHONEME_TABLE.get(cur.get("value", "X"), PHONEME_TABLE["X"])

    # Smooth edge blend with neighbor cue for organic Pixar transitions
    if t - cur["start"] < blend_sec and idx > 0:
        prev = cues[idx - 1]
        v_prev = PHONEME_TABLE.get(prev.get("value", "X"), PHONEME_TABLE["X"])
        w = max(0.0, min(1.0, (t - cur["start"]) / blend_sec))
        w = w * w * (3.0 - 2.0 * w)
        return tuple(v_prev[k] * (1.0 - w) + v_cur[k] * w for k in range(4))

    if cur["end"] - t < blend_sec and idx + 1 < len(cues):
        nxt = cues[idx + 1]
        v_nxt = PHONEME_TABLE.get(nxt.get("value", "X"), PHONEME_TABLE["X"])
        w = max(0.0, min(1.0, (cur["end"] - t) / blend_sec))
        w = w * w * (3.0 - 2.0 * w)
        return tuple(v_nxt[k] * (1.0 - w) + v_cur[k] * w for k in range(4))

    return v_cur


# ---------------------------------------------------------------------------
# Shot Plan Matching ne-otvechat-v1.mp4 (Vertical 9:16 Pixar Cinematography)
# ---------------------------------------------------------------------------

# Zoey world face ~ (-0.36, 0.04, 1.44); Max world face ~ (0.36, 0.07, 1.54); Phone ~ (0.0, -0.74, 0.834)
SHOTS_PLAN = [
    {
        "id": 2,
        "start": 0.733,
        "end": 1.633,
        "speaker": "zoey",
        "zoey_emo": "curious",
        "max_emo": "nervous",
        "cam_start": (-0.10, -1.20, 1.47),
        "cam_end": (-0.14, -1.14, 1.47),
        "target_start": (-0.36, 0.04, 1.44),
        "target_end": (-0.36, 0.04, 1.45),
        "lens_start": 68.0,
        "lens_end": 71.0,
        "fstop": 2.0,
        "phone_buzz": True,
    },
    {
        "id": 3,
        "start": 1.633,
        "end": 2.483,
        "speaker": "none",
        "zoey_emo": "curious",
        "max_emo": "nervous",
        "cam_start": (0.04, -1.04, 1.26),
        "cam_end": (0.02, -0.97, 1.20),
        "target_start": (0.00, -0.74, 0.834),
        "target_end": (0.00, -0.74, 0.834),
        "lens_start": 64.0,
        "lens_end": 74.0,
        "fstop": 2.2,
        "phone_buzz": True,
    },
    {
        "id": 4,
        "start": 2.483,
        "end": 3.700,
        "speaker": "none",
        "zoey_emo": "skeptical",
        "max_emo": "nervous",
        "cam_start": (0.00, -2.68, 1.43),
        "cam_end": (0.00, -2.56, 1.42),
        "target_start": (0.00, 0.05, 1.26),
        "target_end": (0.00, 0.05, 1.27),
        "lens_start": 38.0,
        "lens_end": 40.0,
        "fstop": 2.8,
        "phone_buzz": False,
    },
    {
        "id": 5,
        "start": 3.700,
        "end": 4.950,
        "speaker": "max",
        "zoey_emo": "skeptical",
        "max_emo": "nervous",
        "cam_start": (0.08, -1.26, 1.56),
        "cam_end": (0.12, -1.20, 1.56),
        "target_start": (0.36, 0.07, 1.52),
        "target_end": (0.36, 0.07, 1.52),
        "lens_start": 64.0,
        "lens_end": 68.0,
        "fstop": 2.0,
        "phone_buzz": False,
    },
    {
        "id": 6,
        "start": 4.950,
        "end": 6.500,
        "speaker": "zoey",
        "zoey_emo": "skeptical",
        "max_emo": "nervous",
        "cam_start": (0.14, -1.06, 1.49),
        "cam_end": (0.10, -1.02, 1.49),
        "target_start": (-0.36, 0.04, 1.44),
        "target_end": (-0.36, 0.04, 1.45),
        "lens_start": 62.0,
        "lens_end": 66.0,
        "fstop": 1.8,
        "phone_buzz": False,
    },
    {
        "id": 7,
        "start": 6.500,
        "end": 7.300,
        "speaker": "none",
        "zoey_emo": "skeptical",
        "max_emo": "shocked",
        "cam_start": (0.20, -0.98, 1.56),
        "cam_end": (0.22, -0.92, 1.56),
        "target_start": (0.36, 0.07, 1.55),
        "target_end": (0.36, 0.07, 1.56),
        "lens_start": 80.0,
        "lens_end": 88.0,
        "fstop": 1.8,
        "phone_buzz": False,
    },
    {
        "id": 8,
        "start": 7.300,
        "end": 9.750,
        "speaker": "max",
        "zoey_emo": "squint",
        "max_emo": "pleading",
        "cam_start": (0.04, -1.44, 1.48),
        "cam_end": (0.08, -1.36, 1.49),
        "target_start": (0.36, 0.07, 1.43),
        "target_end": (0.36, 0.07, 1.44),
        "lens_start": 56.0,
        "lens_end": 60.0,
        "fstop": 2.2,
        "phone_buzz": False,
    },
    {
        "id": 9,
        "start": 9.750,
        "end": 10.500,
        "speaker": "none",
        "zoey_emo": "squint",
        "max_emo": "pleading",
        "cam_start": (-0.22, -0.94, 1.47),
        "cam_end": (-0.24, -0.88, 1.47),
        "target_start": (-0.36, 0.04, 1.45),
        "target_end": (-0.36, 0.04, 1.45),
        "lens_start": 84.0,
        "lens_end": 92.0,
        "fstop": 1.8,
        "phone_buzz": False,
    },
]


def get_active_shot(t):
    for s in SHOTS_PLAN:
        if s["start"] <= t < s["end"]:
            return s
    return SHOTS_PLAN[-1]


# ---------------------------------------------------------------------------
# CloudRig Character Actor (Works identically on Rain/Zoey & Snow/Max)
# ---------------------------------------------------------------------------

def _find_bone(rig, candidates, fallback_substr=None):
    for c in candidates:
        pb = rig.pose.bones.get(c)
        if pb is not None:
            return pb
    if fallback_substr:
        for pb in rig.pose.bones:
            nl = pb.name.lower()
            if all(s in nl for s in fallback_substr) and not any(
                nl.startswith(p) for p in ("def-", "str-", "mch-", "org-", "p-", "dsp-", "aim-", "tan-", "bb-", "n-", "hlp-")
            ):
                return pb
    return None


class CloudRigActor:
    def __init__(self, rig, is_snow=False, blink_offset=0.4):
        self.rig = rig
        self.is_snow = is_snow
        self.blink_offset = blink_offset

        self.jaw = _find_bone(rig, ("Jaw", "MSTR-Jaw"), ("jaw",))
        self.lip_top = _find_bone(rig, ("MSTR-UpperLip", "MSTR-Lip_Top", "MSTR-Lip_Top_Center"))
        self.lip_bot = _find_bone(rig, ("MSTR-LowerLip", "MSTR-Lip_Bottom", "MSTR-Lip_Bottom_Center"))
        self.corner_l = _find_bone(rig, ("ACT-Lips_Corner.L", "Lip_Corner.L"), ("lip", "corner", ".l"))
        self.corner_r = _find_bone(rig, ("ACT-Lips_Corner.R", "Lip_Corner.R"), ("lip", "corner", ".r"))

        self.lid_up_l = _find_bone(rig, ("ACT-Eyelid_Upper.L", "Eyelid_Upper.L", "MSTR-Eyelid_Upper.L"), ("eyelid", "upper", ".l"))
        self.lid_up_r = _find_bone(rig, ("ACT-Eyelid_Upper.R", "Eyelid_Upper.R", "MSTR-Eyelid_Upper.R"), ("eyelid", "upper", ".r"))
        self.lid_lo_l = _find_bone(rig, ("ACT-Eyelid_Lower.L", "Eyelid_Lower.L", "MSTR-Eyelid_Lower.L"), ("eyelid", "lower", ".l"))
        self.lid_lo_r = _find_bone(rig, ("ACT-Eyelid_Lower.R", "Eyelid_Lower.R", "MSTR-Eyelid_Lower.R"), ("eyelid", "lower", ".r"))

        self.brow_l = _find_bone(rig, ("MSTR-Eyebrow.L", "Eyebrow.L", "Eyebrow1.L"), ("eyebrow", ".l"))
        self.brow_r = _find_bone(rig, ("MSTR-Eyebrow.R", "Eyebrow.R", "Eyebrow1.R"), ("eyebrow", ".r"))

        self.head = _find_bone(rig, ("FK-Head", "Head"))
        self.neck = _find_bone(rig, ("FK-Neck", "Neck"))
        self.chest = _find_bone(rig, ("MSTR-Chest", "FK-Chest"))
        self.eye_tgt = _find_bone(rig, ("TGT-Eyes", "MSTR-Eyes", "Eyes"), ("tgt", "eye"))

        self.forearm_r = _find_bone(rig, ("FK-Forearm.R", "FK-ForeArm.R", "Forearm.R"))
        self.ik_hand_r = _find_bone(rig, ("IK-Hand.R", "IK-Hand_Loc.R", "IK-Wrist.R"))

        # Remember clean base pose after pose_character_relaxed()
        self.base_ik_hand_r_loc = self.ik_hand_r.location.copy() if self.ik_hand_r else Vector((0, 0, 0))
        self.base_forearm_r_quat = self.forearm_r.rotation_quaternion.copy() if self.forearm_r else Quaternion()

        found = {
            "jaw": self.jaw.name if self.jaw else None,
            "lips": (self.lip_top.name if self.lip_top else None, self.lip_bot.name if self.lip_bot else None),
            "corners": (self.corner_l.name if self.corner_l else None, self.corner_r.name if self.corner_r else None),
            "lids": (self.lid_up_l.name if self.lid_up_l else None, self.lid_up_r.name if self.lid_up_r else None),
            "brows": (self.brow_l.name if self.brow_l else None, self.brow_r.name if self.brow_r else None),
            "head": self.head.name if self.head else None,
            "chest": self.chest.name if self.chest else None,
            "eye_tgt": self.eye_tgt.name if self.eye_tgt else None,
        }
        print(f"  [Actor] {rig.name}: {found}", flush=True)

    def _blink_amount(self, t):
        # Natural blink every ~2.7 seconds, lasting 0.16s
        period = 2.65
        phase = (t + self.blink_offset) % period
        if phase < 0.08:
            return math.sin((phase / 0.08) * math.pi * 0.5)
        if phase < 0.16:
            return math.cos(((phase - 0.08) / 0.08) * math.pi * 0.5)
        return 0.0

    def evaluate(self, t, is_speaking, phoneme_vals, emotion="neutral", look_dir_x=0.0):
        jaw_deg, wide, pucker, lip_open = phoneme_vals if is_speaking else (0.0, 0.0, 0.0, 0.0)
        down = Vector((0.0, 0.0, -1.0))

        # 1) Lip-sync: Jaw + Lips + Corners (singularity-free armature +X hinge axis ALWAYS opens chin downward!)
        if self.jaw is not None:
            extra_jaw = 5.5 if (not is_speaking and emotion == "shocked") else 0.0
            total_jaw_deg = jaw_deg + extra_jaw
            jaw_axis_local = (self.jaw.bone.matrix_local.to_3x3().inverted() @ Vector((1.0, 0.0, 0.0))).normalized()
            self.jaw.lock_rotation = (False, False, False)
            self.jaw.lock_rotation_w = False
            self.jaw.rotation_mode = "QUATERNION"
            self.jaw.rotation_quaternion = Quaternion(jaw_axis_local, math.radians(total_jaw_deg))

        if self.lip_top is not None:
            translate_bone_world_delta(self.lip_top, Vector((0.0, -pucker * 0.8, lip_open * 0.6)))
        if self.lip_bot is not None:
            translate_bone_world_delta(self.lip_bot, Vector((0.0, -pucker * 0.8, -lip_open * 0.6)))

        # Emotion mouth smile/grimace layered with phoneme width
        emo_smile_z = 0.0
        emo_wide = 0.0
        if emotion == "nervous":
            emo_smile_z = 0.004
            emo_wide = 0.004
        elif emotion == "pleading":
            emo_smile_z = -0.004
        elif emotion == "squint":
            emo_smile_z = -0.002
            emo_wide = -0.002
        elif emotion == "curious":
            emo_smile_z = 0.002

        if self.corner_l is not None:
            translate_bone_world_delta(self.corner_l, Vector((wide + emo_wide, -pucker, emo_smile_z)))
        if self.corner_r is not None:
            translate_bone_world_delta(self.corner_r, Vector((-(wide + emo_wide), -pucker, emo_smile_z)))

        # 2) Blinks & Squints on eyelids
        blink = self._blink_amount(t)
        squint = 0.48 if emotion == "squint" else 0.0
        wide_eye = -0.25 if emotion == "shocked" else 0.0
        upper_drop = -0.015 * max(blink, squint) - 0.004 * wide_eye
        lower_raise = 0.006 * squint + 0.002 * blink

        for pb in (self.lid_up_l, self.lid_up_r):
            if pb is not None:
                translate_bone_world_delta(pb, Vector((0.0, 0.0, upper_drop)))
        for pb in (self.lid_lo_l, self.lid_lo_r):
            if pb is not None:
                translate_bone_world_delta(pb, Vector((0.0, 0.0, lower_raise)))

        # 3) Expressive Eyebrows (curious, skeptical, nervous, shocked, pleading, squint)
        speak_pulse = (0.0025 * math.sin(t * 7.5)) if is_speaking else 0.0
        bl_z, br_z, brow_in = 0.0, 0.0, 0.0
        if emotion == "curious":
            bl_z, br_z = 0.007 + speak_pulse, 0.003 + speak_pulse
        elif emotion == "skeptical":
            bl_z, br_z, brow_in = -0.005 + speak_pulse, 0.004 + speak_pulse, 0.003
        elif emotion == "nervous":
            bl_z, br_z, brow_in = 0.006 + speak_pulse, 0.006 + speak_pulse, 0.004
        elif emotion == "shocked":
            bl_z, br_z = 0.010, 0.010
        elif emotion == "pleading":
            bl_z, br_z, brow_in = 0.008 + speak_pulse, 0.008 + speak_pulse, 0.005
        elif emotion == "squint":
            bl_z, br_z, brow_in = -0.007, -0.006, 0.005

        if self.brow_l is not None:
            translate_bone_world_delta(self.brow_l, Vector((-brow_in, 0.0, bl_z)))
        if self.brow_r is not None:
            translate_bone_world_delta(self.brow_r, Vector((brow_in, 0.0, br_z)))

        # 4) Eye Aim Target (subtle darting when nervous, focused on partner otherwise)
        if self.eye_tgt is not None:
            dart = 0.045 * math.sin(t * 3.8) if emotion == "nervous" else 0.0
            translate_bone_world_delta(self.eye_tgt, Vector((look_dir_x * 0.10 + dart, 0.0, 0.01 * math.sin(t * 1.4))))

        # 5) Lively Head Acting + Speech Emphasis Nods + Breathing
        base_yaw = 9.0 if not self.is_snow else -9.0
        speak_amp = 1.0 if is_speaking else 0.25
        nod = 3.8 * speak_amp * math.sin(t * 5.2) + 1.4 * math.sin(t * 1.7)
        yaw_wave = 3.5 * math.sin(t * 1.5 + (0.0 if not self.is_snow else 1.3))
        tilt = 2.6 * speak_amp * math.cos(t * 2.8)
        if emotion == "squint":
            tilt += 7.5
            nod += 3.0
        elif emotion == "shocked":
            nod -= 4.5
        elif emotion == "pleading":
            tilt -= 5.0
            nod += 2.5 * math.sin(t * 6.0)

        if self.head is not None:
            self.head.lock_rotation = (False, False, False)
            self.head.rotation_mode = "XYZ"
            self.head.rotation_euler = Euler((
                math.radians(1.5 + nod),
                math.radians(base_yaw + yaw_wave),
                math.radians(tilt),
            ), "XYZ")

        if self.neck is not None:
            self.neck.lock_rotation = (False, False, False)
            self.neck.rotation_mode = "XYZ"
            self.neck.rotation_euler = Euler((
                math.radians(0.8 * math.sin(t * 1.8)),
                math.radians(base_yaw * 0.35),
                0.0,
            ), "XYZ")

        if self.chest is not None:
            self.chest.lock_rotation = (False, False, False)
            self.chest.rotation_mode = "XYZ"
            breath = 1.6 * math.sin(t * 2.1 + (0.0 if not self.is_snow else 0.9))
            self.chest.rotation_euler = Euler((
                math.radians(breath),
                0.0,
                math.radians(-base_yaw * 0.28),
            ), "XYZ")

        # 6) Max's Pleading Arm Gesture (raises right wrist with BLACK WRISTWATCH during Shot 8!)
        if self.is_snow:
            plead_w = 1.0 if emotion == "pleading" else 0.0
            gesture_bob = 0.03 * math.sin(t * 5.5) if (plead_w > 0.5 and is_speaking) else 0.0
            if self.ik_hand_r is not None and self.base_ik_hand_r_loc.length > 1e-4:
                # IK mode active on Snow: lift right hand upward & slightly forward toward table/Zoey
                extra = Vector((-0.08 * plead_w, -0.22 * plead_w, (0.28 + gesture_bob) * plead_w))
                delta_loc = self.ik_hand_r.bone.matrix_local.to_3x3().inverted() @ extra
                self.ik_hand_r.location = self.base_ik_hand_r_loc + delta_loc
            elif self.forearm_r is not None:
                if plead_w > 0.5:
                    rotate_bone_toward(self.forearm_r, Vector((0.0, -0.85, 0.52)).normalized(), 58.0 + 8.0 * math.sin(t * 5.5))
                else:
                    self.forearm_r.rotation_quaternion = self.base_forearm_r_quat


# ---------------------------------------------------------------------------
# Main Render Pipeline
# ---------------------------------------------------------------------------

def append_character(scene, blend_path, col_name, shift_loc, rot_z_deg, scale_val=1.0):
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


def main():
    args = parse_args()
    os.makedirs(args.frames_dir, exist_ok=True)
    scene = bpy.context.scene

    # Clear startup cube/light/camera
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    is_gpu = configure_cycles(scene, cpu_samples=8, gpu_samples=16, exposure=-0.28)
    if args.force_cpu_fast:
        is_gpu = False

    # High-speed persistent data + clean subdiv=1 for smooth multi-frame animation rendering!
    scene.cycles.samples = 16 if is_gpu else 8
    scene.cycles.adaptive_threshold = 0.035 if is_gpu else 0.055
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.render.use_simplify = True
    scene.render.simplify_subdivision_render = 1
    scene.render.simplify_subdivision = 1
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True

    if is_gpu:
        fps = 24
        res_x, res_y = 540, 960
        start_time, end_time = 0.733, 10.500   # Full 9.77s (8 cinematic cuts, Shots 2..9!)
    else:
        fps = 12
        res_x, res_y = 360, 640
        start_time, end_time = 3.700, 9.750    # Fast 6.05s dialogue showcase (Shots 5..8, 73 frames!)

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100

    # Load Rhubarb cues
    with open(args.rhubarb_json, "r", encoding="utf-8") as f:
        rhubarb_data = json.load(f)
    cues = rhubarb_data.get("mouthCues", [])
    print(f"=== Pixar 3D Episode Engine | Device={'GPU' if is_gpu else 'CPU'} | {res_x}x{res_y} @ {fps}fps | {start_time:.2f}s..{end_time:.2f}s | {len(cues)} mouth cues ===", flush=True)

    # Append Zoey & Max from our restyled studio rigs
    zoey_blend = os.path.join(args.rigs_dir, "zoey_pixar.blend")
    max_blend = os.path.join(args.rigs_dir, "max_pixar.blend")
    append_character(scene, zoey_blend, "CH-rain", shift_loc=(-0.36, 0.14, 0.0), rot_z_deg=15.0, scale_val=1.0)
    append_character(scene, max_blend, "CH-snow", shift_loc=(0.36, 0.18, 0.0), rot_z_deg=-15.0, scale_val=0.96)

    # Guarantee clean eye/widget/scarf visibility
    set_collection_visibility(scene, "snow-eyes-viewport", True)
    set_collection_visibility(scene, "snow-eyes-render", False)
    for hide_col in ("rain-rig-widgets", "rain-rig-helpers", "snow.rig.widgets", "snow.rig.helpers"):
        set_collection_visibility(scene, hide_col, False)
    for o in scene.objects:
        ln = o.name.lower()
        if any(k in ln for k in ("scarf", "wgt", "widget")):
            o.hide_render = True
            o.hide_viewport = True

    rig_zoey = bpy.data.objects.get("RIG-rain")
    rig_max = bpy.data.objects.get("RIG-Snow")

    # Apply self-verifying relaxed arm poses BEFORE creating actors so base poses are captured!
    pose_character_relaxed(rig_zoey, is_snow=False, head_yaw_deg=9.0, head_pitch_deg=1.5)
    pose_character_relaxed(rig_max, is_snow=True, head_yaw_deg=-9.0, head_pitch_deg=1.5)

    actor_zoey = CloudRigActor(rig_zoey, is_snow=False, blink_offset=0.35)
    actor_max = CloudRigActor(rig_max, is_snow=True, blink_offset=1.40)

    # Build cozy evening kitchen with UV-mapped phone screen
    phone_obj = build_evening_kitchen(scene, floor_z=0.0, phone_tex_path=args.phone_tex)
    phone_base_loc = phone_obj.location.copy()
    phone_base_rot = phone_obj.rotation_euler.copy()

    # Single dynamic Pixar camera + focus target
    focus_empty = bpy.data.objects.new("CamMain_Focus", None)
    scene.collection.objects.link(focus_empty)
    cam_data = bpy.data.cameras.new("CamMain")
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = focus_empty
    cam_obj = bpy.data.objects.new("CamMain", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    duration = end_time - start_time
    total_frames = max(1, int(round(duration * fps)))

    # Write render metadata immediately so post-encoder knows exact audio offset & fps
    meta = {
        "is_gpu": is_gpu,
        "fps": fps,
        "width": res_x,
        "height": res_y,
        "start_time": start_time,
        "end_time": end_time,
        "duration": duration,
        "total_frames": total_frames,
    }
    with open(args.meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    t0 = time.time()
    rendered_count = 0

    for idx in range(total_frames):
        frame_num = idx + 1
        out_frame = os.path.join(args.frames_dir, f"frame_{frame_num:04d}.png")
        if os.path.exists(out_frame) and os.path.getsize(out_frame) > 5000:
            continue

        t = start_time + idx / float(fps)
        shot = get_active_shot(t)
        u = max(0.0, min(1.0, (t - shot["start"]) / max(1e-4, shot["end"] - shot["start"])))
        # Smooth ease-in-out camera push
        u_smooth = u * u * (3.0 - 2.0 * u)

        # Camera + subtle organic handheld Pixar breathing
        c_loc = Vector(shot["cam_start"]).lerp(Vector(shot["cam_end"]), u_smooth)
        c_loc += Vector((0.004 * math.sin(t * 1.9), 0.0, 0.004 * math.cos(t * 1.5)))
        t_loc = Vector(shot["target_start"]).lerp(Vector(shot["target_end"]), u_smooth)
        cam_obj.location = c_loc
        focus_empty.location = t_loc
        cam_data.lens = shot["lens_start"] + (shot["lens_end"] - shot["lens_start"]) * u_smooth
        cam_data.dof.aperture_fstop = shot["fstop"]
        cam_obj.rotation_euler = (t_loc - c_loc).to_track_quat("-Z", "Y").to_euler()

        # Vibrating phone on table during Shots 2 & 3
        if shot.get("phone_buzz"):
            buzz = math.sin(t * 58.0) * (1.0 if (t % 0.75) < 0.45 else 0.0)
            phone_obj.location = phone_base_loc + Vector((0.0028 * buzz, 0.0018 * math.cos(t * 64.0), 0.0))
            phone_obj.rotation_euler = Euler((0.0, 0.0, phone_base_rot.z + math.radians(1.6 * buzz)), "XYZ")
        else:
            phone_obj.location = phone_base_loc
            phone_obj.rotation_euler = phone_base_rot

        # Sample Rhubarb phoneme & strictly route to active speaker only!
        ph = sample_rhubarb_smooth(cues, t)
        speaker = shot["speaker"]
        actor_zoey.evaluate(t, is_speaking=(speaker == "zoey"), phoneme_vals=ph, emotion=shot["zoey_emo"], look_dir_x=0.35)
        actor_max.evaluate(t, is_speaking=(speaker == "max"), phoneme_vals=ph, emotion=shot["max_emo"], look_dir_x=-0.35)

        if rig_zoey is not None:
            rig_zoey.update_tag()
        if rig_max is not None:
            rig_max.update_tag()
        phone_obj.update_tag()
        scene.frame_set(frame_num)
        bpy.context.view_layer.update()

        scene.render.filepath = out_frame
        bpy.ops.render.render(write_still=True)
        rendered_count += 1

        if frame_num == 1 or frame_num % 10 == 0 or frame_num == total_frames:
            elapsed = time.time() - t0
            sec_per_f = elapsed / max(1, rendered_count)
            eta_min = (sec_per_f * (total_frames - frame_num)) / 60.0
            pct = 100.0 * frame_num / total_frames
            print(
                f"🎬 Кадр {frame_num}/{total_frames} ({pct:.0f}%) | Шот #{shot['id']} ({speaker}) | "
                f"{sec_per_f:.2f} с/кадр | осталось ~{eta_min:.1f} мин",
                flush=True,
            )

    total_min = (time.time() - t0) / 60.0
    print(f"✅ Все {total_frames} кадров отрендерены за {total_min:.1f} мин!", flush=True)


if __name__ == "__main__":
    main()
