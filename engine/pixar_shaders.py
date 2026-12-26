"""
Pixar-style Cycles Look-Dev, SSS Shaders, Cozy Evening Kitchen Set & GPU Setup
for Blender 4.2 LTS (headless Linux GPU / Google Colab T4).
"""
import math
import bpy


def configure_cycles_gpu(scene, samples=32, width=720, height=1280, fps=24):
    """Enable Cycles GPU (OptiX with CUDA fallback) + OpenImageDenoise + AgX Punchy."""
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps

    # Color management: AgX with Punchy look gives modern theatrical Pixar contrast
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.2

    # Cycles quality & speed tuning for Tesla T4
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 3

    # Activate NVIDIA GPU (CUDA starts instantly on T4 without OptiX compile freeze)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    gpu_activated = False
    for backend in ("CUDA", "OPTIX"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                print(f"[PixarStudio] Cycles GPU enabled: {backend} ({[d.name for d in gpus]})", flush=True)
                gpu_activated = True
                break
        except Exception as e:
            print(f"[PixarStudio] Backend {backend} skipped: {e}", flush=True)

    if not gpu_activated:
        scene.cycles.device = "CPU"
        print("[PixarStudio] WARNING: No GPU found, falling back to Cycles CPU", flush=True)


def setup_compositor_bloom(scene):
    """Add subtle theatrical Fog Glow bloom in Blender 4.2 compositor."""
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    rl = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    glare.threshold = 1.25
    glare.size = 7
    glare.mix = -0.65  # subtle studio halation, never washed out

    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], comp.inputs["Image"])


def upgrade_avatar_to_pixar_shaders(root_objects):
    """Upgrade imported GLB character materials into Pixar Cycles Look-Dev (SSS skin, glossy eyes, woven cloth)."""
    visited = set()
    for obj in root_objects:
        if obj.type != "MESH" or not obj.data.materials:
            continue
        for mat in obj.data.materials:
            if not mat or mat.name in visited or not mat.use_nodes:
                continue
            visited.add(mat.name)
            lname = (mat.name + "_" + obj.name).lower()

            bsdf = None
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    bsdf = node
                    break
            if not bsdf:
                continue

            # 1) Skin: warm Pixar Subsurface Scattering (SSS) so ears/cheeks glow softly
            if any(k in lname for k in ("skin", "head", "body", "face", "wolf3d_head", "wolf3d_body")):
                if "Subsurface Weight" in bsdf.inputs:
                    bsdf.inputs["Subsurface Weight"].default_value = 0.32
                if "Subsurface Scale" in bsdf.inputs:
                    bsdf.inputs["Subsurface Scale"].default_value = 0.012
                if "Subsurface Radius" in bsdf.inputs:
                    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
                if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
                    bsdf.inputs["Roughness"].default_value = 0.42
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.45
                if "Sheen Weight" in bsdf.inputs:
                    bsdf.inputs["Sheen Weight"].default_value = 0.15
                print(f"[PixarShader] Applied SSS Skin -> {mat.name}")

            # 2) Eyes: glossy wet cornea for bright Pixar catchlights
            elif any(k in lname for k in ("eye", "cornea", "iris")):
                if "Roughness" in bsdf.inputs:
                    bsdf.inputs["Roughness"].default_value = 0.04
                if "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = 1.0
                if "Coat Roughness" in bsdf.inputs:
                    bsdf.inputs["Coat Roughness"].default_value = 0.02
                print(f"[PixarShader] Applied Glossy Eye -> {mat.name}")

            # 3) Hair: soft studio sheen specular
            elif "hair" in lname:
                if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
                    bsdf.inputs["Roughness"].default_value = 0.36
                if "Sheen Weight" in bsdf.inputs:
                    bsdf.inputs["Sheen Weight"].default_value = 0.45
                print(f"[PixarShader] Applied Studio Hair -> {mat.name}")

            # 4) Clothing / Fabric: matte woven feel with peach-fuzz rim sheen
            elif any(k in lname for k in ("outfit", "top", "shirt", "bottom", "cloth", "sweater")):
                if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
                    bsdf.inputs["Roughness"].default_value = 0.82
                if "Sheen Weight" in bsdf.inputs:
                    bsdf.inputs["Sheen Weight"].default_value = 0.65
                print(f"[PixarShader] Applied Woven Fabric -> {mat.name}")


def _make_pbr_mat(name, color, roughness=0.5, metallic=0.0, coat=0.0, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def build_pixar_kitchen_set(center_z=0.0):
    """Build a cozy Pixar evening kitchen backdrop with warm green lamp + cool twilight window."""
    # Dark warm ambient world so cinematic lights dominate
    world = bpy.context.scene.world
    if not world:
        world = bpy.data.worlds.new("PixarEveningWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.04, 0.05, 0.09, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    mat_wall = _make_pbr_mat("KitchenWallSage", (0.46, 0.56, 0.45), roughness=0.82)
    mat_tile = _make_pbr_mat("KitchenTileWhite", (0.86, 0.84, 0.78), roughness=0.22, coat=0.4)
    mat_wood = _make_pbr_mat("KitchenWoodWarm", (0.36, 0.20, 0.10), roughness=0.45, coat=0.15)
    mat_fridge = _make_pbr_mat("MintRetroFridge", (0.52, 0.76, 0.72), roughness=0.18, coat=0.8)
    mat_lamp_green = _make_pbr_mat("PendantGreenEnamel", (0.08, 0.25, 0.13), roughness=0.22, metallic=0.2, coat=0.6)
    mat_bulb = _make_pbr_mat("WarmBulb", (1.0, 0.82, 0.52), roughness=0.1, emission=(1.0, 0.78, 0.42), emission_strength=18.0)
    mat_sky = _make_pbr_mat("TwilightSky", (0.06, 0.12, 0.26), roughness=1.0, emission=(0.08, 0.16, 0.38), emission_strength=2.2)

    # Back kitchen wall
    bpy.ops.mesh.primitive_plane_add(size=7.0, location=(0.0, 1.85, center_z + 1.8), rotation=(math.radians(90), 0, 0))
    bpy.context.active_object.data.materials.append(mat_wall)

    # Backsplash white tile band
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 1.80, center_z + 1.15), scale=(6.0, 0.04, 0.55))
    bpy.context.active_object.data.materials.append(mat_tile)

    # Wooden counter behind character
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 1.55, center_z + 0.45), scale=(5.0, 0.55, 0.90))
    bpy.context.active_object.data.materials.append(mat_wood)

    # Pastel mint retro fridge on the left (creates creamy bokeh silhouette!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.82, 1.35, center_z + 1.05), scale=(0.72, 0.65, 2.0))
    fridge = bpy.context.active_object
    bpy.ops.object.modifier_add(type="BEVEL")
    fridge.modifiers["Bevel"].width = 0.07
    fridge.modifiers["Bevel"].segments = 4
    bpy.ops.object.shade_smooth()
    fridge.data.materials.append(mat_fridge)

    # Colorful glossy magnets on the fridge (iconic Zoey backdrop bokeh!)
    magnet_specs = [
        ("MagnetRed", (0.85, 0.18, 0.16), (-0.70, 1.01, center_z + 1.68)),
        ("MagnetBlue", (0.16, 0.45, 0.85), (-0.95, 1.01, center_z + 1.54)),
        ("MagnetOrange", (0.95, 0.56, 0.12), (-0.64, 1.01, center_z + 1.46)),
    ]
    for mname, mcol, mloc in magnet_specs:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.045, depth=0.02, location=mloc, rotation=(math.radians(90), 0, 0))
        bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.materials.append(_make_pbr_mat(mname, mcol, roughness=0.15, coat=0.8))

    # Evening kitchen window on the right (cool blue moonlight backdrop)
    bpy.ops.mesh.primitive_plane_add(size=1.1, location=(0.95, 1.79, center_z + 1.72), rotation=(math.radians(90), 0, 0))
    bpy.context.active_object.data.materials.append(mat_sky)
    for fx, fz, sx, sz in [
        (0.95, center_z + 2.27, 1.18, 0.07),
        (0.95, center_z + 1.17, 1.18, 0.07),
        (0.40, center_z + 1.72, 0.07, 1.16),
        (1.50, center_z + 1.72, 0.07, 1.16),
        (0.95, center_z + 1.72, 0.04, 1.10),
        (0.95, center_z + 1.72, 1.10, 0.04),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(fx, 1.76, fz), scale=(sx, 0.06, sz))
        bpy.context.active_object.data.materials.append(mat_wood)

    # Overhead green pendant lamp
    bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.32, radius2=0.06, depth=0.22, location=(0.0, -0.1, center_z + 2.38))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_lamp_green)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.07, location=(0.0, -0.1, center_z + 2.27))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_bulb)

    # === PIXAR 3-POINT CINEMATIC LIGHTING ===
    # 1) Warm Golden Key Light (from overhead kitchen pendant & slightly camera-left)
    bpy.ops.object.light_add(type="AREA", location=(-0.65, -1.25, center_z + 2.15))
    key = bpy.context.active_object
    key.data.energy = 85.0
    key.data.color = (1.0, 0.87, 0.70)
    key.data.size = 0.85
    key.rotation_euler = (math.radians(62), 0.0, math.radians(-28))

    # 2) Soft Warm Fill Light (camera-right, prevents harsh black shadows on face)
    bpy.ops.object.light_add(type="AREA", location=(1.15, -1.10, center_z + 1.55))
    fill = bpy.context.active_object
    fill.data.energy = 26.0
    fill.data.color = (1.0, 0.92, 0.84)
    fill.data.size = 1.4
    fill.rotation_euler = (math.radians(82), 0.0, math.radians(48))

    # 3) Cool Twilight Rim Light (behind character from evening window -> separates hair/shoulders!)
    bpy.ops.object.light_add(type="AREA", location=(0.85, 1.05, center_z + 1.95))
    rim = bpy.context.active_object
    rim.data.energy = 75.0
    rim.data.color = (0.55, 0.76, 1.0)
    rim.data.size = 0.75
    rim.rotation_euler = (math.radians(-68), 0.0, math.radians(145))

    # 4) Subtle Eye Catchlight (tiny warm highlight in eyes)
    bpy.ops.object.light_add(type="POINT", location=(0.22, -0.95, center_z + 1.68))
    catch = bpy.context.active_object
    catch.data.energy = 4.5
    catch.data.color = (1.0, 0.96, 0.90)
    catch.data.shadow_soft_size = 0.06
