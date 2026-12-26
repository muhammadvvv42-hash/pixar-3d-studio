"""
Rhubarb Lip Sync -> Blender 4.2 Oculus/ARKit Shape Keys + Procedural Pixar Acting
(Natural blinks, eyebrow expression, breathing, relaxed arm pose, head nods, camera motion).
"""
import json
import math
import bpy


# Rhubarb phoneme codes (A..H, X) mapped to Oculus visemes & ARKit fallbacks
RHUBARB_TO_VISEMES = {
    "X": {"viseme_sil": 1.0},
    "A": {"viseme_PP": 0.95, "mouthClose": 0.35},
    "B": {"viseme_kk": 0.70, "viseme_DD": 0.40, "jawOpen": 0.22},
    "C": {"viseme_E": 0.85, "jawOpen": 0.42, "mouthSmileLeft": 0.18, "mouthSmileRight": 0.18},
    "D": {"viseme_aa": 0.95, "jawOpen": 0.68},
    "E": {"viseme_O": 0.90, "jawOpen": 0.48, "mouthFunnel": 0.45},
    "F": {"viseme_U": 0.90, "mouthPucker": 0.65, "jawOpen": 0.20},
    "G": {"viseme_FF": 0.90, "jawOpen": 0.16},
    "H": {"viseme_nn": 0.75, "viseme_TH": 0.40, "jawOpen": 0.30},
}

ALL_MOUTH_KEYS = set()
for _m in RHUBARB_TO_VISEMES.values():
    ALL_MOUTH_KEYS.update(_m.keys())


def relax_tpose_arms(armature):
    """Bring stiff T-pose arms down into a natural, relaxed Pixar standing pose."""
    if not armature or armature.type != "ARMATURE":
        return
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")

    pose_adjustments = {
        # Standard Mixamo / Ready Player Me bone names
        "LeftArm": (math.radians(6), math.radians(0), math.radians(66)),
        "RightArm": (math.radians(6), math.radians(0), math.radians(-66)),
        "LeftForeArm": (math.radians(14), math.radians(18), math.radians(10)),
        "RightForeArm": (math.radians(14), math.radians(-18), math.radians(-10)),
        "LeftShoulder": (0.0, 0.0, math.radians(6)),
        "RightShoulder": (0.0, 0.0, math.radians(-6)),
    }

    for bname, rot in pose_adjustments.items():
        # Match exact or prefixed (e.g. mixamorig:LeftArm)
        pb = armature.pose.bones.get(bname)
        if not pb:
            for cand in armature.pose.bones:
                if cand.name.endswith(bname):
                    pb = cand
                    break
        if pb:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = rot
            pb.keyframe_insert(data_path="rotation_euler", frame=1)

    bpy.ops.object.mode_set(mode="OBJECT")


def apply_rhubarb_lipsync(meshes, rhubarb_json_path, fps=24, total_frames=120):
    """Apply frame-accurate Rhubarb lip-sync cues to all avatar meshes with shape keys."""
    with open(rhubarb_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cues = data.get("mouthCues", [])
    print(f"[LipSync] Loaded {len(cues)} Rhubarb phoneme cues")

    # Find every mesh that owns shape keys (Head, Teeth, Avatar, etc.)
    keyed_meshes = [
        m for m in meshes
        if m.type == "MESH" and m.data.shape_keys and m.data.shape_keys.key_blocks
    ]
    if not keyed_meshes:
        print("[LipSync] WARNING: No shape keys found on avatar meshes!")
        return cues

    for m in keyed_meshes:
        kblocks = m.data.shape_keys.key_blocks
        avail = set(kblocks.keys())
        used_mouth = [k for k in ALL_MOUTH_KEYS if k in avail]
        print(f"[LipSync] Mesh '{m.name}' matched {len(used_mouth)} mouth shape keys: {used_mouth[:8]}...")

        if not used_mouth:
            continue

        # Reset all mouth keys at frame 1
        for k in used_mouth:
            kblocks[k].value = 0.0
            kblocks[k].keyframe_insert(data_path="value", frame=1)

        # Insert smooth keyframes per Rhubarb cue
        for cue in cues:
            val = cue["value"]
            f_start = max(1, int(round(cue["start"] * fps)) + 1)
            f_end = min(total_frames, max(f_start + 1, int(round(cue["end"] * fps)) + 1))
            f_peak = min(f_end, f_start + max(1, (f_end - f_start) // 3))

            target_map = RHUBARB_TO_VISEMES.get(val, {})
            for k in used_mouth:
                target_w = target_map.get(k, 0.0)
                kblocks[k].value = target_w
                kblocks[k].keyframe_insert(data_path="value", frame=f_peak)

        # Set smooth Bezier interpolation so mouth transitions feel organic
        if m.data.shape_keys.animation_data and m.data.shape_keys.animation_data.action:
            for fc in m.data.shape_keys.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"

    return cues


def apply_procedural_pixar_acting(armature, meshes, cues, fps=24, total_frames=120):
    """Add Pixar-style eye blinks, eyebrow reactions, subtle head acting & breathing."""
    # 1) Eye blinks & subtle expressive eyebrows on shape-keyed meshes
    keyed_meshes = [
        m for m in meshes
        if m.type == "MESH" and m.data.shape_keys and m.data.shape_keys.key_blocks
    ]
    # Speech active frames (when mouth is not 'X')
    speech_frames = set()
    for c in cues:
        if c["value"] != "X":
            for fr in range(int(c["start"] * fps) + 1, int(c["end"] * fps) + 2):
                speech_frames.add(fr)

    blink_frames = [int(fps * 1.15), int(fps * 3.45)]
    for m in keyed_meshes:
        kb = m.data.shape_keys.key_blocks
        # Natural asymmetric blinks
        for bk in ("eyeBlinkLeft", "eyeBlinkRight", "eyesClosed"):
            if bk in kb:
                kb[bk].value = 0.0
                kb[bk].keyframe_insert(data_path="value", frame=1)
                for bf in blink_frames:
                    if bf + 5 <= total_frames:
                        kb[bk].value = 0.0
                        kb[bk].keyframe_insert(data_path="value", frame=max(1, bf - 2))
                        kb[bk].value = 1.0
                        kb[bk].keyframe_insert(data_path="value", frame=bf)
                        kb[bk].value = 0.0
                        kb[bk].keyframe_insert(data_path="value", frame=bf + 4)

        # Expressive eyebrows & subtle warm smile/squint accents synced to speech
        for ek, amp in [("browInnerUp", 0.35), ("browOuterUpLeft", 0.22), ("browOuterUpRight", 0.22)]:
            if ek in kb:
                for fr in range(1, total_frames + 1, max(1, fps // 3)):
                    speaking = 1.0 if fr in speech_frames else 0.15
                    wave = 0.5 + 0.5 * math.sin(fr * 0.19)
                    kb[ek].value = amp * speaking * wave
                    kb[ek].keyframe_insert(data_path="value", frame=fr)

    # 2) Subtle breathing + lively head acting on armature bones
    if not armature or armature.type != "ARMATURE":
        return

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")

    def find_bone(short):
        pb = armature.pose.bones.get(short)
        if pb:
            return pb
        for cand in armature.pose.bones:
            if cand.name.endswith(short):
                return cand
        return None

    head = find_bone("Head")
    neck = find_bone("Neck")
    spine = find_bone("Spine2") or find_bone("Spine1") or find_bone("Spine")

    step = max(1, fps // 6)
    for fr in range(1, total_frames + 1, step):
        t = (fr - 1) / float(fps)
        speaking = 1.0 if fr in speech_frames else 0.25

        if head:
            head.rotation_mode = "XYZ"
            pitch = math.radians(3.2 * speaking * math.sin(t * 3.4) + 1.2 * math.sin(t * 1.1))
            yaw = math.radians(4.5 * math.sin(t * 1.35))
            roll = math.radians(2.8 * speaking * math.cos(t * 2.1))
            head.rotation_euler = (pitch, yaw, roll)
            head.keyframe_insert(data_path="rotation_euler", frame=fr)

        if neck:
            neck.rotation_mode = "XYZ"
            neck.rotation_euler = (math.radians(1.2 * math.sin(t * 1.7)), math.radians(1.8 * math.sin(t * 1.1)), 0.0)
            neck.keyframe_insert(data_path="rotation_euler", frame=fr)

        if spine:
            spine.rotation_mode = "XYZ"
            breath = math.radians(1.4 * math.sin(t * 2.0))
            spine.rotation_euler = (breath, 0.0, 0.0)
            spine.keyframe_insert(data_path="rotation_euler", frame=fr)

    bpy.ops.object.mode_set(mode="OBJECT")
