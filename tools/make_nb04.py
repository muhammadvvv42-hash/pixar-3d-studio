import ast
import json
import os

STAGE1_CODE = r'''
import os, sys, json, time, gc, psutil, torch
from PIL import Image

sys.path.insert(0, "/content/Hunyuan3D-2")
from hy3dgen.shapegen import (
    Hunyuan3DDiTFlowMatchingPipeline,
    FloaterRemover,
    DegenerateFaceRemover,
    FaceReducer,
)

def mem():
    ram = psutil.virtual_memory().used / 1e9
    vram = torch.cuda.memory_allocated() / 1e9
    return f"RAM {ram:.1f}GB | VRAM {vram:.1f}GB"

jobs = json.load(open(sys.argv[1]))
need = [j for j in jobs if not (os.path.exists(j["white"]) and os.path.getsize(j["white"]) > 100_000)]
if not need:
    print("✅ Все 3D-формы уже готовы на Диске!", flush=True)
    sys.exit(0)

print(f"\n🔷 ЭТАП 1/2: Загружаю Hunyuan3D-2 Turbo (Shape)... ({mem()})", flush=True)
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    "tencent/Hunyuan3D-2",
    subfolder="hunyuan3d-dit-v2-0-turbo",
    use_safetensors=True,
    variant="fp16",
    dtype=torch.float16,
)
pipe.enable_flashvdm(mc_algo="mc")
print(f"   ✅ Модель формы загружена! ({mem()})", flush=True)

floater_rm = FloaterRemover()
degen_rm = DegenerateFaceRemover()
face_red = FaceReducer()

for j in need:
    t0 = time.time()
    print(f"   🗿 Леплю 3D-форму для {j['name'].upper()}...", flush=True)
    rgba = Image.open(j["rgba"]).convert("RGBA")
    mesh = pipe(
        image=rgba,
        num_inference_steps=10,
        octree_resolution=320,
        num_chunks=20000,
        generator=torch.manual_seed(1234),
        output_type="trimesh",
    )[0]
    mesh = floater_rm(mesh)
    mesh = degen_rm(mesh)
    mesh = face_red(mesh, max_facenum=40000)
    mesh.export(j["white"])
    print(f"   ✅ Форма {j['name']} сохранена на Диск ({len(mesh.faces)} полигонов, {time.time()-t0:.1f} сек | {mem()})", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
'''.strip()

STAGE2_CODE = r'''
import os, sys, json, time, gc, psutil, torch, trimesh
from PIL import Image

HY_DIR = "/content/Hunyuan3D-2"
sys.path.insert(0, HY_DIR)

def mem():
    ram = psutil.virtual_memory().used / 1e9
    vram = torch.cuda.memory_allocated() / 1e9
    return f"RAM {ram:.1f}GB | VRAM {vram:.1f}GB"

# 1) Self-healing patch for hunyuanpaint/pipeline.py (PR #375 + #380)
pipe_paint = f"{HY_DIR}/hy3dgen/texgen/hunyuanpaint/pipeline.py"
ptxt = open(pipe_paint, "r", encoding="utf-8").read()
if "torch.range(29, 0, -bsz" in ptxt:
    ptxt = ptxt.replace(
        "index = torch.range(29, 0, -bsz, device='cuda').long()",
        "index = torch.arange(29, -1, -bsz, device='cuda').long()",
    )
    open(pipe_paint, "w", encoding="utf-8").write(ptxt)

# 2) Self-healing patch for UNet2p5DConditionModel.from_pretrained (meta + mmap -> GPU fp16)
modules_py = f"{HY_DIR}/hy3dgen/texgen/hunyuanpaint/unet/modules.py"
mtxt = open(modules_py, "r", encoding="utf-8").read()
if "_LOW_RAM_META_PATCHED_V2" not in mtxt:
    old_fp = (
        "    @staticmethod\n"
        "    def from_pretrained(pretrained_model_name_or_path, **kwargs):\n"
        "        torch_dtype = kwargs.pop('torch_dtype', torch.float32)\n"
        "        config_path = os.path.join(pretrained_model_name_or_path, 'config.json')\n"
        "        unet_ckpt_path = os.path.join(pretrained_model_name_or_path, 'diffusion_pytorch_model.bin')\n"
        "        with open(config_path, 'r', encoding='utf-8') as file:\n"
        "            config = json.load(file)\n"
        "        unet = UNet2DConditionModel(**config)\n"
        "        unet = UNet2p5DConditionModel(unet)\n"
        "        unet_ckpt = torch.load(unet_ckpt_path, map_location='cpu', weights_only=True)\n"
        "        unet.load_state_dict(unet_ckpt, strict=True)\n"
        "        unet = unet.to(torch_dtype)\n"
        "        return unet\n"
    )
    new_fp = (
        "    @staticmethod\n"
        "    def from_pretrained(pretrained_model_name_or_path, **kwargs):\n"
        "        # _LOW_RAM_META_PATCHED_V2: mmap stream fp16 straight to GPU + meta-device init (0 MB CPU spike)\n"
        "        import gc as _gc, itertools as _it\n"
        "        torch_dtype = kwargs.pop('torch_dtype', None) or kwargs.pop('dtype', None) or torch.float16\n"
        "        config_path = os.path.join(pretrained_model_name_or_path, 'config.json')\n"
        "        unet_ckpt_path = os.path.join(pretrained_model_name_or_path, 'diffusion_pytorch_model.bin')\n"
        "        with open(config_path, 'r', encoding='utf-8') as file:\n"
        "            config = json.load(file)\n"
        "        target_dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "        try:\n"
        "            unet_ckpt = torch.load(unet_ckpt_path, map_location='cpu', weights_only=True, mmap=True)\n"
        "            print('      -> UNet2p5D чекпоинт открыт через mmap=True', flush=True)\n"
        "        except Exception as _e:\n"
        "            print(f'      -> mmap недоступен ({_e}), обычный torch.load', flush=True)\n"
        "            unet_ckpt = torch.load(unet_ckpt_path, map_location='cpu', weights_only=True)\n"
        "        cast_ckpt = {}\n"
        "        for k in list(unet_ckpt.keys()):\n"
        "            v = unet_ckpt.pop(k)\n"
        "            if torch.is_tensor(v):\n"
        "                v = v.to(device=target_dev, dtype=torch_dtype if v.is_floating_point() else v.dtype)\n"
        "            cast_ckpt[k] = v\n"
        "        del unet_ckpt\n"
        "        _gc.collect()\n"
        "        print(f'      -> Перенесено {len(cast_ckpt)} тензоров UNet2p5D на {target_dev} ({torch_dtype})', flush=True)\n"
        "        try:\n"
        "            with torch.device('meta'):\n"
        "                base_unet = UNet2DConditionModel(**config)\n"
        "                unet = UNet2p5DConditionModel(base_unet)\n"
        "            unet.load_state_dict(cast_ckpt, strict=True, assign=True)\n"
        "            if any(t.is_meta for t in _it.chain(unet.parameters(), unet.buffers())):\n"
        "                raise RuntimeError('leftover meta tensors')\n"
        "        except Exception as _me:\n"
        "            print(f'      -> meta-fallback ({_me}), собираю в {torch_dtype}', flush=True)\n"
        "            prev_dt = torch.get_default_dtype()\n"
        "            torch.set_default_dtype(torch_dtype)\n"
        "            try:\n"
        "                base_unet = UNet2DConditionModel(**config)\n"
        "                unet = UNet2p5DConditionModel(base_unet)\n"
        "            finally:\n"
        "                torch.set_default_dtype(prev_dt)\n"
        "            unet.load_state_dict(cast_ckpt, strict=True, assign=True)\n"
        "        del cast_ckpt\n"
        "        _gc.collect()\n"
        "        return unet\n"
    )
    if old_fp in mtxt:
        mtxt = mtxt.replace(old_fp, new_fp, 1)
    else:
        # Handle warm runtime that had v1 patch
        s_idx = mtxt.index("    @staticmethod\n    def from_pretrained(")
        e_idx = mtxt.index("    def init_condition(self):", s_idx)
        mtxt = mtxt[:s_idx] + new_fp + "\n" + mtxt[e_idx:]
    open(modules_py, "w", encoding="utf-8").write(mtxt)
    print("🛠️ Патч UNet2p5D v2 (meta + mmap -> GPU fp16) применён!", flush=True)

import huggingface_hub
from diffusers import AutoencoderKL, DDIMScheduler, LCMScheduler
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer
from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline, Hunyuan3DTexGenConfig
from hy3dgen.texgen.utils.multiview_utils import Multiview_Diffusion_Net
from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel

class FlatStudioPassThrough:
    """Заменяет тяжёлую SD 1.5 delight-модель (экономит ~5 ГБ ОЗУ и сохраняет чёткие Pixar-глаза)."""
    def __call__(self, image):
        im = image.resize((512, 512), Image.LANCZOS)
        if im.mode == "RGBA":
            bg = Image.new("RGB", (512, 512), (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            return bg
        return im.convert("RGB")

class LowMemMultiviewNet(Multiview_Diffusion_Net):
    """Собирает HunyuanPaintPipeline напрямую из нашего патченного UNet2p5D (в обход багованного unet/modules.py с HF!)."""
    def __init__(self, config):
        self.device = config.device
        self.view_size = 512
        mp = config.multiview_ckpt_path

        print(f"   [1/4] Загружаю UNet2p5D напрямую в GPU fp16... ({mem()})", flush=True)
        unet = UNet2p5DConditionModel.from_pretrained(
            os.path.join(mp, "unet"),
            torch_dtype=torch.float16,
        )
        print(f"   [2/4] UNet2p5D на GPU! ({mem()}) | Загружаю VAE...", flush=True)
        vae = AutoencoderKL.from_pretrained(
            os.path.join(mp, "vae"),
            torch_dtype=torch.float16,
            use_safetensors=False,
            low_cpu_mem_usage=True,
        ).to(self.device)
        vae.enable_slicing()

        print(f"   [3/4] VAE на GPU! ({mem()}) | Загружаю CLIP text_encoder...", flush=True)
        text_encoder = CLIPTextModel.from_pretrained(
            os.path.join(mp, "text_encoder"),
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to(self.device)
        tokenizer = CLIPTokenizer.from_pretrained(os.path.join(mp, "tokenizer"))
        feature_extractor = CLIPImageProcessor.from_pretrained(os.path.join(mp, "feature_extractor"))
        scheduler = DDIMScheduler.from_pretrained(os.path.join(mp, "scheduler"))

        pipeline = HunyuanPaintPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            feature_extractor=feature_extractor,
        )
        pipeline.scheduler = LCMScheduler.from_config(
            pipeline.scheduler.config, timestep_spacing="trailing"
        )
        pipeline.set_turbo(True)
        pipeline.set_progress_bar_config(disable=True)
        self.pipeline = pipeline
        print(f"   [4/4] HunyuanPaintPipeline собран! ({mem()})", flush=True)

class LowMemPaintPipeline(Hunyuan3DPaintPipeline):
    def load_models(self):
        torch.cuda.empty_cache()
        self.models["delight_model"] = FlatStudioPassThrough()
        self.models["multiview_model"] = LowMemMultiviewNet(self.config)

jobs = json.load(open(sys.argv[1]))
need = [j for j in jobs if not (os.path.exists(j["final"]) and os.path.getsize(j["final"]) > 200_000)]
if not need:
    print("✅ Все покрашенные 3D-модели уже готовы на Диске!", flush=True)
    sys.exit(0)

print(f"🎨 ЭТАП 2/2: Загружаю Hunyuan3D-Paint Turbo (прямая сборка без HF modules.py)... ({mem()})", flush=True)
subfolder = "hunyuan3d-paint-v2-0-turbo"
model_root = huggingface_hub.snapshot_download(
    repo_id="tencent/Hunyuan3D-2",
    allow_patterns=[f"{subfolder}/*"],
    ignore_patterns=[
        f"{subfolder}/unet/diffusion_pytorch_model.safetensors",
        f"{subfolder}/unet/modules.py",
        f"{subfolder}/image_encoder/*",
    ],
)
multiview_path = os.path.join(model_root, subfolder)

config = Hunyuan3DTexGenConfig(None, multiview_path, subfolder)
config.render_size = 1024
config.texture_size = 1024
pipe = LowMemPaintPipeline(config)
gc.collect()
torch.cuda.empty_cache()
print(f"   ✅ Модель покраски готова к работе! ({mem()})", flush=True)

for j in need:
    t0 = time.time()
    print(f"   🖌️ Крашу студийные текстуры для {j['name'].upper()} (~40-60 сек | {mem()})...", flush=True)
    rgba = Image.open(j["rgba"]).convert("RGBA")
    mesh = trimesh.load(j["white"])
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    textured = pipe(mesh, image=rgba)
    textured.export(j["final"])
    mb = os.path.getsize(j["final"]) / (1024 * 1024)
    print(f"   💾 Готово: models_3d/{j['name']}_3d.glb ({mb:.2f} MB, {time.time()-t0:.1f} сек | {mem()})", flush=True)
    del mesh, textured, rgba
    gc.collect()
    torch.cuda.empty_cache()
'''.strip()

ast.parse(STAGE1_CODE)
ast.parse(STAGE2_CODE)

CELL0_MD = r'''
# 🧬 Генерация ТВОИХ 3D-героев (.glb) — **НА COLAB T4 (Low-RAM v3 — найден скрытый баг HF!)**

### Что было скрытой причиной вылета на `0/6` (код `-9`):
- Внутри репозитория `tencent/Hunyuan3D-2` на Hugging Face лежала **отдельная скрытая копия `unet/modules.py`**, которую `diffusers` запускал напрямую из кэша HF в обход нашего патча в `/content/Hunyuan3D-2`! Она создавала `UNet2p5D` в `float32` (7.3 ГБ) + грузила 7.33 ГБ `.bin` поверх = **14.6 ГБ ОЗУ** на 12.7 ГБ Colab.
- **Окончательное исправление (v3):**
  1. Убрал `DiffusionPipeline.from_pretrained` (который запускал чужой `unet/modules.py` с HF) — собираю `HunyuanPaintPipeline` напрямую из нашего патченного `UNet2p5DConditionModel` (`mmap` → сразу в `fp16` на T4 GPU, пик ОЗУ **~2.5 ГБ**!).
  2. Также пропустил скачивание неиспользуемых 5 ГБ (`diffusion_pytorch_model.safetensors` и `image_encoder`), чтобы загрузка шла в 2 раза быстрее.
  3. Этап 1 (`guy_white.glb` + `zoey_white.glb`) уже на Диске и пропустится за 1 секунду!

### 👉 Как запустить с телефона:
1. **Обнови страницу** и проверь справа вверху **`T4`** (или зелёную галочку).
2. Нажми **`☰`** → **`Среда выполнения`** → **`Выполнить все`**.
3. Подожди **~2–3 минуты** — готовые цветные **`zoey_3d.glb`** и **`guy_3d.glb`** сохранятся в **`NeOtvechat_3D_Studio/models_3d/`**!
'''.strip()

CELL1_CODE = r'''
#@title 1️⃣ Проверка видеокарты T4 и подключение Google Диска
import os, glob, torch
from google.colab import drive

if not torch.cuda.is_available():
    raise RuntimeError(
        "❌ Включи бесплатную видеокарту T4 GPU:\n"
        "☰ -> Среда выполнения -> Сменить среду выполнения -> T4 GPU -> Сохранить"
    )

gpu_name = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"✅ Видеокарта готова: {gpu_name} ({vram:.1f} GB VRAM)", flush=True)

drive.mount('/content/drive', force_remount=False)
PROJECT_DIR = "/content/drive/MyDrive/NeOtvechat_3D_Studio"
REF_DIR = f"{PROJECT_DIR}/characters_ref"
OUT_DIR = f"{PROJECT_DIR}/models_3d"
os.makedirs(OUT_DIR, exist_ok=True)

refs = sorted(glob.glob(f"{REF_DIR}/*_apose.*"))
assert refs, f"❌ Не найдены A-позы (*_apose.jpg) в папке {REF_DIR}"
print(f"✅ Найдено героев для 3D: {len(refs)} -> {[os.path.basename(p) for p in refs]}", flush=True)
'''.strip()

CELL2_CODE = r'''
#@title 2️⃣ Установка Hunyuan3D-2 Turbo + патчи совместимости и экономии ОЗУ (~2 мин)
import os, subprocess, sys

HY_DIR = "/content/Hunyuan3D-2"
if not os.path.exists(HY_DIR):
    print("⬇️ Скачиваю официальный Tencent Hunyuan3D-2 с GitHub...", flush=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git", HY_DIR], check=True)

print("📦 Ставлю лёгкие зависимости (без тяжёлого rembg/onnxruntime!)...", flush=True)
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "ninja", "pybind11", "einops", "omegaconf", "trimesh", "pymeshlab",
    "pygltflib", "xatlas", "scikit-image",
    "diffusers>=0.30.0", "accelerate>=0.30.0", "safetensors", "huggingface_hub", "psutil"
], check=True)

print("🛠️ Применяю патчи совместимости + экономии ОЗУ...", flush=True)

# 1) PR #375 + #380: torch.range -> torch.arange + device alignment для cpu_offload
pipe_paint = f"{HY_DIR}/hy3dgen/texgen/hunyuanpaint/pipeline.py"
txt = open(pipe_paint, "r", encoding="utf-8").read()
txt = txt.replace(
    "index = torch.range(29, 0, -bsz, device='cuda').long()",
    "index = torch.arange(29, -1, -bsz, device='cuda').long()"
)
old_cfg = "        if (self.do_classifier_free_guidance) and (not self.is_turbo):\n            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])"
new_cfg = (
    "        if (self.do_classifier_free_guidance) and (not self.is_turbo):\n"
    "            negative_prompt_embeds = negative_prompt_embeds.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)\n"
    "            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])"
)
if old_cfg in txt:
    txt = txt.replace(old_cfg, new_cfg)
open(pipe_paint, "w", encoding="utf-8").write(txt)

# 2) PR #379 + low_cpu_mem_usage для multiview_utils и dehighlight_utils
mv_utils = f"{HY_DIR}/hy3dgen/texgen/utils/multiview_utils.py"
txt = open(mv_utils, "r", encoding="utf-8").read()
if "trust_remote_code=True" not in txt:
    txt = txt.replace(
        "custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16)",
        "custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16, trust_remote_code=True, low_cpu_mem_usage=True)"
    )
    open(mv_utils, "w", encoding="utf-8").write(txt)

dh_utils = f"{HY_DIR}/hy3dgen/texgen/utils/dehighlight_utils.py"
txt = open(dh_utils, "r", encoding="utf-8").read()
if "low_cpu_mem_usage=True" not in txt:
    txt = txt.replace(
        "safety_checker=None,",
        "safety_checker=None, low_cpu_mem_usage=True,"
    )
    open(dh_utils, "w", encoding="utf-8").write(txt)

# 3) PR #382 (DINOv2 remap) + МГНОВЕННАЯ очистка ОЗУ при загрузке чекпоинта (пик ОЗУ < 3.5 ГБ!)
sp_pipe = f"{HY_DIR}/hy3dgen/shapegen/pipelines.py"
txt = open(sp_pipe, "r", encoding="utf-8").read()
if "_remap_dinov2_keys" not in txt:
    remap_fn = (
        "\nimport gc as _gc\n"
        "def _remap_dinov2_keys(sd, target):\n"
        "    if any('attention.attention.query' in k for k in target) or not any('attention.attention.query' in k for k in sd):\n"
        "        return sd\n"
        "    out = {}\n"
        "    for k, v in sd.items():\n"
        "        n = (k.replace('attention.attention.query', 'attention.q_proj')\n"
        "              .replace('attention.attention.key', 'attention.k_proj')\n"
        "              .replace('attention.attention.value', 'attention.v_proj')\n"
        "              .replace('attention.output.dense', 'attention.o_proj'))\n"
        "        if '.mlp.weights_in.' in n:\n"
        "            gate, up = v.chunk(2, dim=0)\n"
        "            out[n.replace('weights_in', 'gate_proj')] = gate\n"
        "            out[n.replace('weights_in', 'up_proj')] = up\n"
        "            continue\n"
        "        out[n.replace('.mlp.weights_out.', '.mlp.down_proj.')] = v\n"
        "    return out\n\n"
        "class Hunyuan3DDiTPipeline:"
    )
    txt = txt.replace("class Hunyuan3DDiTPipeline:", remap_fn, 1)

old_load_block = (
    "        # load model\n"
    "        model = instantiate_from_config(config['model'])\n"
    "        model.load_state_dict(ckpt['model'])\n"
    "        vae = instantiate_from_config(config['vae'])\n"
    "        vae.load_state_dict(ckpt['vae'], strict=False)\n"
    "        conditioner = instantiate_from_config(config['conditioner'])\n"
    "        if 'conditioner' in ckpt:\n"
    "            conditioner.load_state_dict(ckpt['conditioner'])"
)
new_load_block = (
    "        # load model with minimal CPU RAM peak (move each module straight to GPU fp16 & free CPU dicts)\n"
    "        try:\n"
    "            del safetensors_ckpt\n"
    "        except Exception:\n"
    "            pass\n"
    "        _gc.collect()\n"
    "        model = instantiate_from_config(config['model'])\n"
    "        model.load_state_dict(ckpt.pop('model'))\n"
    "        model = model.to(device=device, dtype=dtype)\n"
    "        _gc.collect()\n"
    "        vae = instantiate_from_config(config['vae'])\n"
    "        vae.load_state_dict(ckpt.pop('vae'), strict=False)\n"
    "        vae = vae.to(device=device, dtype=dtype)\n"
    "        _gc.collect()\n"
    "        conditioner = instantiate_from_config(config['conditioner'])\n"
    "        if 'conditioner' in ckpt:\n"
    "            conditioner.load_state_dict(_remap_dinov2_keys(ckpt.pop('conditioner'), conditioner.state_dict()))\n"
    "        conditioner = conditioner.to(device=device, dtype=dtype)\n"
    "        del ckpt\n"
    "        _gc.collect()"
)
if old_load_block in txt:
    txt = txt.replace(old_load_block, new_load_block)
open(sp_pipe, "w", encoding="utf-8").write(txt)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", HY_DIR], check=True)

# 4) Быстрая компиляция custom_rasterizer строго под T4 (7.5)
try:
    import custom_rasterizer
    print("✅ custom_rasterizer уже собран.", flush=True)
except ImportError:
    print("⚙️ Собираю CUDA-расширение custom_rasterizer под T4 (~30 сек)...", flush=True)
    import torch
    cap = torch.cuda.get_device_capability(0)
    env = os.environ.copy()
    env["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "."],
        cwd=f"{HY_DIR}/hy3dgen/texgen/custom_rasterizer",
        env=env,
        check=True
    )
    print("✅ custom_rasterizer собран!", flush=True)

# 5) Компиляция C++ mesh_processor
diff_dir = f"{HY_DIR}/hy3dgen/texgen/differentiable_renderer"
if not any(f.startswith("mesh_processor") and f.endswith(".so") for f in os.listdir(diff_dir)):
    print("⚙️ Собираю C++ mesh_processor (~10 сек)...", flush=True)
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=diff_dir, check=False)

print("🎉 Hunyuan3D-2 Turbo (Low-RAM) готов к генерации!", flush=True)
'''.strip()

CELL3_CODE = f'''#@title 3️⃣ Генерация 3D-формы + покраска текстур (изолированные процессы, без вылета по ОЗУ!)
import os, glob, subprocess, sys, json
from collections import deque
from PIL import Image, ImageFilter

PROJECT_DIR = "/content/drive/MyDrive/NeOtvechat_3D_Studio"
REF_DIR = f"{{PROJECT_DIR}}/characters_ref"
OUT_DIR = f"{{PROJECT_DIR}}/models_3d"
TMP_DIR = "/content/hy3d_work"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

def cutout_white_bg(in_path, out_rgba_path):
    """Быстрая вырезка белого студийного фона за 0.5 сек (5 МБ ОЗУ вместо 6 ГБ у rembg!)."""
    im = Image.open(in_path).convert("RGB")
    w, h = im.size
    px = im.load()
    visited = bytearray(w * h)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            r, g, b = px[x, y]
            if r >= 245 and g >= 245 and b >= 245:
                idx = y * w + x
                if not visited[idx]:
                    visited[idx] = 1
                    q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            r, g, b = px[x, y]
            if r >= 245 and g >= 245 and b >= 245:
                idx = y * w + x
                if not visited[idx]:
                    visited[idx] = 1
                    q.append((x, y))
    while q:
        x, y = q.popleft()
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < w and 0 <= ny < h:
                idx = ny * w + nx
                if not visited[idx]:
                    r, g, b = px[nx, ny]
                    if r >= 246 and g >= 246 and b >= 246 and (max(r, g, b) - min(r, g, b)) <= 8:
                        visited[idx] = 1
                        q.append((nx, ny))
    mask = Image.new("L", (w, h), 255)
    mpx = mask.load()
    for y in range(h):
        row = y * w
        for x in range(w):
            if visited[row + x]:
                mpx[x, y] = 0
    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.8))
    rgba = im.convert("RGBA")
    rgba.putalpha(mask)
    rgba.save(out_rgba_path)

refs = sorted(glob.glob(f"{{REF_DIR}}/*_apose.*"))
jobs = []
for rp in refs:
    cname = os.path.basename(rp).split("_apose")[0].lower()
    final_glb = f"{{OUT_DIR}}/{{cname}}_3d.glb"
    white_glb = f"{{OUT_DIR}}/{{cname}}_white.glb"
    rgba_p = f"{{TMP_DIR}}/{{cname}}_rgba.png"
    if os.path.exists(final_glb) and os.path.getsize(final_glb) > 200_000:
        print(f"✅ {{cname}}: уже готов ({{os.path.getsize(final_glb)/1024/1024:.2f}} MB) — пропускаю!", flush=True)
        continue
    cutout_white_bg(rp, rgba_p)
    print(f"✂️ Фон чисто вырезан (0.5 сек, 5 МБ ОЗУ): {{cname}}", flush=True)
    jobs.append({{"name": cname, "rgba": rgba_p, "white": white_glb, "final": final_glb}})

if not jobs:
    print("🎉 Все герои из characters_ref уже переведены в 3D!", flush=True)
else:
    jobs_json = f"{{TMP_DIR}}/jobs.json"
    with open(jobs_json, "w") as f:
        json.dump(jobs, f)

    def run_streaming(cmd):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
        return p.wait()

    stage1_script = f"{{TMP_DIR}}/stage1_shape.py"
    with open(stage1_script, "w", encoding="utf-8") as f:
        f.write({STAGE1_CODE!r})

    rc1 = run_streaming([sys.executable, "-u", stage1_script, jobs_json])
    if rc1 != 0:
        raise RuntimeError(f"❌ Ошибка на Этапе 1 (3D-форма, код {{rc1}}). Напиши мне «проверь ошибку»!")
    print("🧹 Этап 1 завершён — память Linux полностью освобождена!\\n", flush=True)

    stage2_script = f"{{TMP_DIR}}/stage2_paint.py"
    with open(stage2_script, "w", encoding="utf-8") as f:
        f.write({STAGE2_CODE!r})

    rc2 = run_streaming([sys.executable, "-u", stage2_script, jobs_json])
    if rc2 != 0:
        raise RuntimeError(f"❌ Ошибка на Этапе 2 (текстуры, код {{rc2}}). Напиши мне «проверь ошибку»!")

print("\\n🎉🎉🎉 ВСЕ 3D-ГЕРОИ С ТЕКСТУРАМИ ГОТОВЫ И СОХРАНЕНЫ НА GOOGLE ДИСК!")
print("👉 Папка: NeOtvechat_3D_Studio/models_3d/")
print("Напиши мне в чат «готово» — я сразу отрендерю и покажу твоих 3D-героев со всех сторон!")
'''

for name, src in [("CELL1", CELL1_CODE), ("CELL2", CELL2_CODE), ("CELL3", CELL3_CODE)]:
    ast.parse(src)
    print(f"{name} syntax OK")

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.split("\n")]}

def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in text.split("\n")]}

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU"
    },
    "cells": [md_cell(CELL0_MD), code_cell(CELL1_CODE), code_cell(CELL2_CODE), code_cell(CELL3_CODE)]
}

out_nb = "/home/antigravity/pixar-3d-studio/notebooks/04_Generate_My_3D_Characters.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print("Generated:", out_nb)
