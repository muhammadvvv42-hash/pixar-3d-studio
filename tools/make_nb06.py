import ast
import json
import os

CELL0_MD = r'''
# 🎬 Рендер живого 3D Pixar-видео — **Зои и Макс с липсинком и звуком (`ne-otvechat-v1.mp4`)**

### Что сделает этот ноутбук (полностью бесплатно):
1. Проверит видеокарту **T4 GPU** (если свободна — сделает **~10 секунд, 8 смен камеры, 24 кадра/сек** за ~4–5 мин; если работаешь на CPU — автоматически сделает **быстрый 6-секундный ролик** за ~5–6 мин!).
2. Автоматически снимет **точный тайминг губ (Rhubarb Lip Sync)** прямо с твоей звуковой дорожки `original_audio.wav`.
3. Поставит **Зои и Макса** в обновлённую **тёплую вечернюю Pixar-кухню** (насыщенный рыжий Макс с опущенными руками, чёрными часами на правой руке и полотенцем на плече; Зои с изумрудными глазами, карандашом в хвосте и серьгами; светящийся вибрирующий телефон `"9 Missed Calls — MOM"`).
4. Отрендерит **живую 3D-анимацию** (речь под звук, моргание, эмоции бровей, кивки головы, жесты руками, смены ракурсов камеры с киношным размытием) и соберёт **готовый MP4 для iPhone**!

### 👉 Как запустить с телефона:
1. Нажми **`☰`** → **`Среда выполнения`** → **`Выполнить все`**.
2. Если вылезет окно про лимит GPU — спокойно нажми **«Подключиться без ускорителя (GPU)»** (скрипт сам переключится в быстрый режим!).
3. Можно спокойно свернуть браузер на ~5 минут. Как закончит — нажми Play прямо здесь или напиши мне **«готово»**!
'''.strip()

CELL1_CODE = r'''
#@title 1️⃣ Подключение Google Диска и проверка GPU / CPU
import os, shutil, subprocess
from google.colab import drive

has_gpu = False
if shutil.which("nvidia-smi"):
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        has_gpu = True
        print(f"🚀 Видеокарта активна: {r.stdout.strip()} (полный режим: ~10 сек, 8 ракурсов, 24 fps!)", flush=True)

if not has_gpu:
    print("✅ Работаю на бесплатном CPU (автоматический быстрый режим: ~6 сек диалога Зои и Макса за ~5–6 мин!)", flush=True)

drive.mount('/content/drive', force_remount=False)
PROJECT_DIR = "/content/drive/MyDrive/NeOtvechat_3D_Studio"
RIGS_DIR = f"{PROJECT_DIR}/rigs_studio"
LOCAL_RIGS = "/content/rigs_studio"
EP_DIR = "/content/episode"
os.makedirs(LOCAL_RIGS, exist_ok=True)
os.makedirs(EP_DIR, exist_ok=True)

# Копируем базовые риги и оригинальную звуковую дорожку на быстрый локальный SSD
for fn in ("rain.blend", "snow.blend"):
    src = f"{RIGS_DIR}/{fn}"
    dst = f"{LOCAL_RIGS}/{fn}"
    assert os.path.exists(src), f"❌ Не найден {src} — сначала прогони Ноутбук 05!"
    if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
        shutil.copy2(src, dst)
    print(f"✅ {fn} готов на SSD ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)

audio_src = f"{PROJECT_DIR}/original_audio.wav"
audio_dst = f"{EP_DIR}/original_audio.wav"
assert os.path.exists(audio_src), f"❌ Не найден звук {audio_src}!"
shutil.copy2(audio_src, audio_dst)
print(f"✅ Оригинальный звук готов ({os.path.getsize(audio_dst)/1e6:.2f} MB)", flush=True)
'''.strip()

CELL2_CODE = r'''
#@title 2️⃣ Установка Blender 5.2 LTS + Rhubarb Lip Sync + синхронизация движка (~40 сек)
import os, shutil, subprocess, urllib.request, zipfile

if not os.path.exists("/usr/local/bin/blender") or not shutil.which("ffmpeg"):
    print("📦 Ставлю системные библиотеки для Blender и ffmpeg...", flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run([
        "apt-get", "install", "-y", "-qq",
        "ffmpeg", "libxkbcommon0", "libxi6", "libxxf86vm1", "libxfixes3",
        "libxrender1", "libgl1", "libegl1", "libsm6", "libice6"
    ], check=False)

BLENDER_BIN = None
for ver in ("5.2.6", "5.2.5", "5.2.4", "4.5.17"):
    series = ".".join(ver.split(".")[:2])
    bdir = f"/opt/blender-{ver}-linux-x64"
    if os.path.exists(f"{bdir}/blender"):
        BLENDER_BIN = f"{bdir}/blender"
        print(f"✅ Blender {ver} уже установлен!", flush=True)
        break
    url = f"https://download.blender.org/release/Blender{series}/blender-{ver}-linux-x64.tar.xz"
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=10) as r:
            if r.status == 200:
                print(f"⬇️ Скачиваю официальный Blender {ver} LTS...", flush=True)
                tar_p = f"/content/blender-{ver}.tar.xz"
                subprocess.run(["curl", "--http1.1", "-fSL", "--retry", "4", "--progress-bar", "-o", tar_p, url], check=True)
                subprocess.run(["tar", "-xJf", tar_p, "-C", "/opt"], check=True)
                os.remove(tar_p)
                BLENDER_BIN = f"{bdir}/blender"
                break
    except Exception:
        continue

assert BLENDER_BIN and os.path.exists(BLENDER_BIN), "❌ Не удалось скачать Blender LTS!"
subprocess.run(["ln", "-sfn", BLENDER_BIN, "/usr/local/bin/blender"], check=True)
print("✅ Готов:", subprocess.check_output(["/usr/local/bin/blender", "--version"], text=True).splitlines()[0], flush=True)

# Установка Rhubarb Lip Sync v1.14.0
RHUBARB_BIN = "/opt/rhubarb/rhubarb"
if not os.path.exists(RHUBARB_BIN):
    rh_url = "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v1.14.0/Rhubarb-Lip-Sync-1.14.0-Linux.zip"
    rh_zip = "/content/rhubarb.zip"
    print("⬇️ Скачиваю Rhubarb Lip Sync v1.14.0...", flush=True)
    rc = subprocess.run(["curl", "--http1.1", "-fSL", "--retry", "4", "-o", rh_zip, rh_url]).returncode
    if rc == 0 and os.path.exists(rh_zip):
        os.makedirs("/opt/rhubarb_ex", exist_ok=True)
        with zipfile.ZipFile(rh_zip, "r") as zf:
            zf.extractall("/opt/rhubarb_ex")
        os.remove(rh_zip)
        for root, _, files in os.walk("/opt/rhubarb_ex"):
            if "rhubarb" in files:
                if os.path.exists("/opt/rhubarb"):
                    shutil.rmtree("/opt/rhubarb")
                shutil.move(root, "/opt/rhubarb")
                os.chmod(RHUBARB_BIN, 0o755)
                break
        print("✅ Rhubarb Lip Sync установлен!", flush=True)
    else:
        print("⚠️ Rhubarb не скачался — сработает встроенный аудио-анализатор губ!", flush=True)
else:
    print("✅ Rhubarb Lip Sync уже установлен!", flush=True)

REPO_DIR = "/content/pixar-3d-studio"
if not os.path.exists(REPO_DIR):
    subprocess.run(
        ["git", "clone", "-b", "studio-v1", "https://github.com/muhammadvvv42-hash/pixar-3d-studio.git", REPO_DIR],
        check=True
    )
else:
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", "studio-v1"], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "reset", "--hard", "origin/studio-v1"], check=True)
print("✅ Студийный движок синхронизирован с GitHub!", flush=True)
'''.strip()

CELL3_CODE = r'''
#@title 3️⃣ Анализ речи (Rhubarb Lip Sync) + генерация экрана телефона «9 Missed Calls» (~5 сек)
import json, math, os, struct, subprocess, wave
from PIL import Image, ImageDraw, ImageFont

EP_DIR = "/content/episode"
AUDIO_WAV = f"{EP_DIR}/original_audio.wav"
LIPSYNC_JSON = f"{EP_DIR}/lipsync.json"
PHONE_TEX = f"{EP_DIR}/phone_screen.png"

def build_audio_envelope_fallback(wav_path, out_json):
    """Запасной чистый WAV-анализатор энергии речи -> фонемы X/A/B/C/D/E."""
    with wave.open(wav_path, "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    fmt = f"<{len(raw)//2}h" if sw == 2 else None
    samples = struct.unpack(fmt, raw)[::ch] if fmt else [0] * 100
    step = max(1, int(sr * 0.05))
    rms_list = []
    for i in range(0, len(samples), step):
        seg = samples[i : i + step]
        if not seg:
            continue
        rms = math.sqrt(sum(s * s for s in seg) / len(seg)) / 32768.0
        rms_list.append(rms)
    peak = max(rms_list) if rms_list else 1.0
    cues = []
    for idx, r in enumerate(rms_list):
        norm = r / max(1e-5, peak)
        if norm < 0.09:
            val = "X"
        elif norm < 0.22:
            val = "B"
        elif norm < 0.42:
            val = "C"
        elif norm < 0.65:
            val = "E" if (idx % 3 == 0) else "D"
        else:
            val = "D"
        t0, t1 = idx * 0.05, (idx + 1) * 0.05
        if cues and cues[-1]["value"] == val:
            cues[-1]["end"] = round(t1, 3)
        else:
            cues.append({"start": round(t0, 3), "end": round(t1, 3), "value": val})
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"mouthCues": cues}, f, indent=2)
    return len(cues)

# 1) Запускаем Rhubarb Lip Sync (фонетический режим — работает с любым языком и музыкой!)
rh_ok = False
if os.path.exists("/opt/rhubarb/rhubarb"):
    print("🗣️ Запускаю Rhubarb Lip Sync на original_audio.wav...", flush=True)
    r = subprocess.run(
        ["/opt/rhubarb/rhubarb", "-r", "phonetic", "-f", "json", "-o", LIPSYNC_JSON, AUDIO_WAV],
        capture_output=True, text=True
    )
    if r.returncode == 0 and os.path.exists(LIPSYNC_JSON):
        n_cues = len(json.load(open(LIPSYNC_JSON)).get("mouthCues", []))
        print(f"✅ Rhubarb Lip Sync готов: {n_cues} точных фонем губ!", flush=True)
        rh_ok = True
    else:
        print(f"⚠️ Rhubarb вернул код {r.returncode}: {r.stderr[:200]}", flush=True)

if not rh_ok:
    n_cues = build_audio_envelope_fallback(AUDIO_WAV, LIPSYNC_JSON)
    print(f"✅ Встроенный аудио-анализатор готов: {n_cues} ключевых фаз рта!", flush=True)

# 2) Рисуем чёткий светящийся экран iPhone («MOM — 9 Missed Calls»)
W, H = 360, 720
img = Image.new("RGB", (W, H), (14, 24, 48))
dr = ImageDraw.Draw(img)
for y in range(H):
    k = y / H
    col = (int(16 + 22 * (1 - k)), int(28 + 38 * (1 - k)), int(62 + 65 * (1 - k)))
    dr.line([(0, y), (W, y)], fill=col)

def load_font(sz):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(fp):
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()

f_time = load_font(62)
f_big = load_font(44)
f_med = load_font(26)
f_sm = load_font(20)

dr.text((102, 54), "21:14", fill=(235, 244, 255), font=f_time)
# Красная карточка входящего звонка
dr.rounded_rectangle([24, 175, W - 24, 385], radius=28, fill=(28, 38, 68), outline=(90, 145, 230), width=3)
dr.ellipse([135, 195, 225, 285], fill=(225, 62, 74))
dr.text((160, 212), "9", fill=(255, 255, 255), font=f_big)
dr.text((120, 298), "MOM", fill=(255, 255, 255), font=f_big)
dr.text((68, 348), "9 Missed Calls", fill=(255, 130, 130), font=f_med)

# Уведомление "DO NOT ANSWER"
dr.rounded_rectangle([32, 415, W - 32, 478], radius=18, fill=(42, 58, 96))
dr.text((66, 434), "Incoming call...", fill=(185, 220, 255), font=f_med)

# Кнопки Отклонить (красная) и Ответить (зелёная)
dr.ellipse([54, 545, 144, 635], fill=(225, 58, 58))
dr.text((84, 576), "X", fill=(255, 255, 255), font=f_big)
dr.ellipse([W - 144, 545, W - 54, 635], fill=(46, 204, 113))
dr.text((W - 122, 574), "OK", fill=(255, 255, 255), font=f_med)
dr.text((54, 648), "Decline", fill=(220, 225, 240), font=f_sm)
dr.text((W - 138, 648), "Answer", fill=(220, 255, 230), font=f_sm)

img.save(PHONE_TEX)
print(f"✅ Текстура светящегося телефона сохранена: {PHONE_TEX}", flush=True)
'''.strip()

CELL4_CODE = r'''
#@title 4️⃣ Обновляю риги Зои/Макса (5 сек) + рендер живого 3D Pixar-видео в Blender 5.2 Cycles (~4–6 мин)
import os, shutil, subprocess

RIGS_DIR = "/content/drive/MyDrive/NeOtvechat_3D_Studio/rigs_studio"
LOCAL_RIGS = "/content/rigs_studio"
EP_DIR = "/content/episode"
FRAMES_DIR = f"{EP_DIR}/frames"
META_JSON = f"{EP_DIR}/render_meta.json"
RESTYLE_SCRIPT = "/content/pixar-3d-studio/engine/restyle_cast.py"
ANIMATE_SCRIPT = "/content/pixar-3d-studio/engine/animate_episode.py"

# Всегда подтягиваем свежие фиксы с GitHub перед рендером
subprocess.run(["git", "-C", "/content/pixar-3d-studio", "fetch", "origin", "studio-v1"], check=True)
subprocess.run(["git", "-C", "/content/pixar-3d-studio", "reset", "--hard", "origin/studio-v1"], check=True)

# Очищаем старые кадры перед новым рендером
if os.path.exists(FRAMES_DIR):
    shutil.rmtree(FRAMES_DIR)
os.makedirs(FRAMES_DIR, exist_ok=True)

def run_blender(label, cmd):
    print(f"\n🎬 {label}...", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        tail.append(line)
        if len(tail) > 60:
            tail.pop(0)
        if any(k in line for k in ("===", "[Cycles]", "[Pose]", "[Actor]", "[Snow", "💾", "🎬", "✅", "Error", "Traceback", "Exception")):
            print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        print("\n--- Последние строки лога Blender ---\n" + "".join(tail), flush=True)
        raise RuntimeError(f"❌ Ошибка Blender на этапе «{label}» (код {rc}). Напиши мне «проверь ошибку»!")

# Быстро обновляем zoey_pixar.blend и max_pixar.blend с вечерней палитрой и опущенными руками Макса (без лишних фото!)
run_blender(
    "Шаг 1/3: Обновляю 3D-риг Зои (вечерние цвета + плотные серьги + карандаш)",
    [
        "/usr/local/bin/blender", "-b", "--enable-autoexec", f"{LOCAL_RIGS}/rain.blend",
        "--python-exit-code", "1", "-P", RESTYLE_SCRIPT, "--",
        "--mode", "zoey", "--out-dir", LOCAL_RIGS, "--skip-render",
    ],
)

run_blender(
    "Шаг 2/3: Обновляю 3D-риг Макса (насыщенный рыжий + тёплая кожа + опущенные руки + часы)",
    [
        "/usr/local/bin/blender", "-b", "--enable-autoexec", f"{LOCAL_RIGS}/snow.blend",
        "--python-exit-code", "1", "-P", RESTYLE_SCRIPT, "--",
        "--mode", "max", "--out-dir", LOCAL_RIGS, "--skip-render",
    ],
)

# Сохраняем обновлённые риги на Google Диск
for fn in ("zoey_pixar.blend", "max_pixar.blend"):
    shutil.copy2(f"{LOCAL_RIGS}/{fn}", f"{RIGS_DIR}/{fn}")

# Рендерим саму 3D-анимацию с липсинком и сменами камеры!
run_blender(
    "Шаг 3/3: Рендерю кадры 3D Pixar-видео с липсинком и актёрской игрой",
    [
        "/usr/local/bin/blender", "-b", "--factory-startup", "--enable-autoexec",
        "--python-exit-code", "1", "-P", ANIMATE_SCRIPT, "--",
        "--rigs-dir", LOCAL_RIGS,
        "--rhubarb-json", f"{EP_DIR}/lipsync.json",
        "--phone-tex", f"{EP_DIR}/phone_screen.png",
        "--frames-dir", FRAMES_DIR,
        "--meta-out", META_JSON,
    ],
)
print("\n🎉 Все кадры отрендерены! Собираю финальный MP4 со звуком в Шаге 5...", flush=True)
'''.strip()

CELL5_CODE = r'''
#@title 5️⃣ Сборка финального iPhone-MP4 со звуком + превью прямо здесь!
import base64, glob, json, os, shutil, subprocess
from PIL import Image, ImageDraw
from IPython.display import HTML, display

PROJECT_DIR = "/content/drive/MyDrive/NeOtvechat_3D_Studio"
EP_DIR = "/content/episode"
FRAMES_DIR = f"{EP_DIR}/frames"
META_JSON = f"{EP_DIR}/render_meta.json"
AUDIO_WAV = f"{EP_DIR}/original_audio.wav"
OUT_LOCAL_MP4 = f"{EP_DIR}/PIXAR_3D_EPISODE_PREVIEW.mp4"
OUT_DRIVE_MP4 = f"{PROJECT_DIR}/PIXAR_3D_EPISODE_PREVIEW.mp4"
OUT_STORYBOARD = f"{PROJECT_DIR}/PIXAR_VIDEO_STORYBOARD.png"

meta = json.load(open(META_JSON))
fps = meta["fps"]
start_t = meta["start_time"]
dur = meta["duration"]

frames = sorted(glob.glob(f"{FRAMES_DIR}/frame_*.png"))
assert len(frames) > 0, "❌ Кадры не найдены!"
print(f"🎞️ Собираю {len(frames)} кадров ({fps} fps, {dur:.2f} сек) + оригинальный звук в HD 720x1280 MP4...", flush=True)

cmd = [
    "ffmpeg", "-y",
    "-framerate", str(fps),
    "-i", f"{FRAMES_DIR}/frame_%04d.png",
    "-ss", f"{start_t:.3f}",
    "-t", f"{dur:.3f}",
    "-i", AUDIO_WAV,
    "-vf", "scale=720:1280:flags=lanczos",
    "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
    "-pix_fmt", "yuv420p", "-crf", "19", "-r", "24",
    "-c:a", "aac", "-b:a", "192k",
    "-shortest", "-movflags", "+faststart",
    OUT_LOCAL_MP4,
]
subprocess.run(cmd, check=True)
shutil.copy2(OUT_LOCAL_MP4, OUT_DRIVE_MP4)
mb = os.path.getsize(OUT_LOCAL_MP4) / (1024 * 1024)
print(f"✅ Готовое видео сохранено на Google Диск: {OUT_DRIVE_MP4} ({mb:.2f} MB)", flush=True)

# Собираем 6-кадровую раскадровку из отрендеренного видео (чтобы быстро проверить все шоты!)
picks = [int(i * (len(frames) - 1) / 5) for i in range(6)]
tw, th = 270, 480
board = Image.new("RGB", (tw * 3 + 40, th * 2 + 64), (12, 14, 22))
dr = ImageDraw.Draw(board)
for idx, fi in enumerate(picks):
    im = Image.open(frames[fi]).convert("RGB").resize((tw, th), Image.LANCZOS)
    col, row = idx % 3, idx // 3
    x0 = 10 + col * (tw + 10)
    y0 = 10 + row * (th + 28)
    dr.text((x0 + 4, y0), f"Frame {fi+1}/{len(frames)}", fill=(235, 240, 255))
    board.paste(im, (x0, y0 + 18))
board.save(OUT_STORYBOARD, optimize=True)
print(f"✅ Раскадровка сохранена: {OUT_STORYBOARD}", flush=True)
print("👉 Смотри видео прямо ниже или на Google Диске, и напиши мне в чат «готово»!", flush=True)

# Встраиваем MP4-плеер прямо в Colab (работает на iPhone Safari!)
if mb < 8.0:
    b64 = base64.b64encode(open(OUT_LOCAL_MP4, "rb").read()).decode("ascii")
    display(HTML(f"""
<div style="text-align:center; padding:12px; background:#0e101a; border-radius:14px;">
  <h3 style="color:#fff; font-family:sans-serif;">🎬 PIXAR 3D EPISODE PREVIEW (Зои и Макс — 9:16 HD)</h3>
  <video width="340" controls playsinline style="border-radius:12px; box-shadow:0 8px 28px rgba(0,0,0,0.6);">
    <source src="data:video/mp4;base64,{b64}" type="video/mp4">
  </video>
</div>
"""))
else:
    print("📱 Видео > 8 MB — открой его прямо из папки NeOtvechat_3D_Studio на Google Диске!", flush=True)
'''.strip()

for name, src in [
    ("CELL1", CELL1_CODE),
    ("CELL2", CELL2_CODE),
    ("CELL3", CELL3_CODE),
    ("CELL4", CELL4_CODE),
    ("CELL5", CELL5_CODE),
]:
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
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "gpuType": "T4",
    },
    "cells": [
        md_cell(CELL0_MD),
        code_cell(CELL1_CODE),
        code_cell(CELL2_CODE),
        code_cell(CELL3_CODE),
        code_cell(CELL4_CODE),
        code_cell(CELL5_CODE),
    ],
}

out_nb = "/home/antigravity/pixar-3d-studio/notebooks/06_Render_Pixar_3D_Episode.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print("Generated:", out_nb)
