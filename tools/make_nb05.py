import ast
import json
import os

CELL0_MD = r'''
# 🎬 Студийные Pixar 3D-герои — **Blender Studio (`Rain` & `Snow`) + Blender 5.2 LTS**

### Что сделает этот ноутбук сам за ~2 минуты (без регистраций и скачиваний на телефон!):
1. Установит новейший **Blender 5.2 LTS** с поддержкой видеокарты **T4 GPU (Cycles CUDA)**.
2. **Сам бесплатно скачает** официальных студийных Pixar-героев **Rain v4** (база для Зои) и **Snow v4** (база для Макса) напрямую с `studio.blender.org` и сохранит их в твой Google Диск (`NeOtvechat_3D_Studio/rigs_studio/`).
3. Считает точные названия всех костей лица, рта, глаз и материалов в JSON — чтобы я сразу точно перекрасил/переодел их в **Зои** и **Макса** и подключил липсинк под твою озвучку.
4. Отрендерит **чёткие студийные портреты (полный рост + лицо крупно)** в Cycles GPU — чтобы ты сразу увидел настоящую Pixar-чистоту!

### 👉 Как запустить с телефона:
1. Сверху проверь, что выбрана видеокарта **`T4`** (`☰` → `Среда выполнения` → `Сменить среду выполнения` → `T4 GPU`).
2. Нажми **`☰`** → **`Среда выполнения`** → **`Выполнить все`**.
3. Подожди ~2–3 минуты и напиши мне в чат **«готово»**!
'''.strip()

CELL1_CODE = r'''
#@title 1️⃣ Проверка видеокарты T4 и подключение Google Диска
import os, torch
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
RIGS_DIR = f"{PROJECT_DIR}/rigs_studio"
os.makedirs(RIGS_DIR, exist_ok=True)
print(f"✅ Папка студийных 3D-ригов готова: {RIGS_DIR}", flush=True)
'''.strip()

CELL2_CODE = r'''
#@title 2️⃣ Установка Blender 5.2 LTS + синхронизация нашего студийного движка (~40 сек)
import os, subprocess, urllib.request

print("📦 Ставлю системные библиотеки для Blender headless...", flush=True)
subprocess.run(
    ["apt-get", "update", "-qq"], check=False
)
subprocess.run([
    "apt-get", "install", "-y", "-qq",
    "libxkbcommon0", "libxi6", "libxxf86vm1", "libxfixes3",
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
                subprocess.run(["curl", "-fSL", "--progress-bar", "-o", tar_p, url], check=True)
                print("📂 Распаковываю Blender...", flush=True)
                subprocess.run(["tar", "-xJf", tar_p, "-C", "/opt"], check=True)
                os.remove(tar_p)
                BLENDER_BIN = f"{bdir}/blender"
                break
    except Exception:
        continue

assert BLENDER_BIN and os.path.exists(BLENDER_BIN), "❌ Не удалось скачать Blender LTS!"
subprocess.run(["ln", "-sfn", BLENDER_BIN, "/usr/local/bin/blender"], check=True)
ver_out = subprocess.check_output(["/usr/local/bin/blender", "--version"], text=True).splitlines()[0]
print(f"✅ Готов: {ver_out}", flush=True)

REPO_DIR = "/content/pixar-3d-studio"
if not os.path.exists(REPO_DIR):
    subprocess.run(
        ["git", "clone", "-b", "studio-v1", "https://github.com/muhammadvvv42-hash/pixar-3d-studio.git", REPO_DIR],
        check=True
    )
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only", "origin", "studio-v1"], check=True)
print("✅ Студийный движок синхронизирован с GitHub!", flush=True)
'''.strip()

CELL3_CODE = r'''
#@title 3️⃣ Бесплатное скачивание Rain v4 и Snow v4 напрямую с Blender Studio (без логина!)
import os, re, shutil, subprocess, urllib.request, zipfile

RIGS_DIR = "/content/drive/MyDrive/NeOtvechat_3D_Studio/rigs_studio"
LOCAL_RIGS = "/content/rigs_studio"
os.makedirs(LOCAL_RIGS, exist_ok=True)
os.makedirs(RIGS_DIR, exist_ok=True)

def fetch_file_robust(url, dst_path):
    """Надёжное скачивание больших файлов с обходом HTTP/2 ошибки curl (код 92)."""
    if os.path.exists(dst_path):
        os.remove(dst_path)
    # 1) curl с жёстким HTTP/1.1 + автодокачка + 5 повторов
    cmd = [
        "curl", "--http1.1", "-fSL",
        "--retry", "5", "--retry-delay", "3", "--retry-all-errors",
        "-C", "-", "-A", "Mozilla/5.0",
        "--progress-bar", "-o", dst_path, url,
    ]
    rc = subprocess.run(cmd).returncode
    if rc == 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) > 1_000_000:
        return

    # 2) Fallback: потоковая загрузка средствами Python (чистый HTTP/1.1)
    print(f"   ⚠️ curl завершился с кодом {rc}, качаю напрямую через Python HTTP/1.1...", flush=True)
    if os.path.exists(dst_path):
        os.remove(dst_path)
    last_err = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dst_path, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                next_mb = 15
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if done >= next_mb * 1024 * 1024:
                        if total:
                            print(f"      ... {done/1e6:.1f} / {total/1e6:.1f} MB", flush=True)
                        else:
                            print(f"      ... {done/1e6:.1f} MB", flush=True)
                        next_mb += 15
            if os.path.getsize(dst_path) > 1_000_000:
                return
        except Exception as e:
            last_err = e
            print(f"   ⚠️ Попытка {attempt}/3: {e}", flush=True)
    raise RuntimeError(f"❌ Не удалось скачать {url}: {last_err}")

def verify_blend_magic(path):
    """Проверяет, что скачался реальный .blend (BLENDER / zstd / gzip), а не HTML-ошибка."""
    head = open(path, "rb").read(8)
    ok = head.startswith(b"BLENDER") or head.startswith(b"\x28\xb5\x2f\xfd") or head.startswith(b"\x1f\x8b")
    assert ok, f"❌ Файл {path} повреждён (заголовок: {head!r})"

def download_studio_rig(name, page_urls):
    drive_blend = f"{RIGS_DIR}/{name}.blend"
    local_blend = f"{LOCAL_RIGS}/{name}.blend"
    if os.path.exists(drive_blend) and os.path.getsize(drive_blend) > 10_000_000:
        mb = os.path.getsize(drive_blend) / (1024 * 1024)
        print(f"✅ {name}.blend уже сохранён на Диске ({mb:.1f} MB) — копирую локально...", flush=True)
        shutil.copy2(drive_blend, local_blend)
        return local_blend

    dl_url = None
    for page_url in page_urls:
        try:
            print(f"🔎 Ищу прямую ссылку для {name.upper()} на {page_url}...", flush=True)
            req = urllib.request.Request(page_url, headers={"User-Agent": "Mozilla/5.0"})
            html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
            m = re.search(r'href="(/download-source/files/[^"\'\s]+\.(?:blend|zip)(?:\?[^"\'\s]*)?)"', html)
            if not m:
                m = re.search(r'href="(https?://[^"\'\s]+\.(?:blend|zip)(?:\?[^"\'\s]*)?)"', html)
            if m:
                raw = m.group(1)
                dl_url = raw if raw.startswith("http") else f"https://studio.blender.org{raw}"
                print(f"   ✅ Нашёл: {dl_url}", flush=True)
                break
        except Exception as e:
            print(f"   ⚠️ {page_url}: {e}", flush=True)

    if not dl_url:
        raise RuntimeError(f"❌ Не удалось найти прямую ссылку на {name}. Напиши мне «проверь ссылку»!")

    clean_path = dl_url.split("?")[0].lower()
    is_zip = clean_path.endswith(".zip")
    tmp_dl = f"{LOCAL_RIGS}/{name}_download.{'zip' if is_zip else 'blend'}"
    print(f"⬇️ Скачиваю официальный студийный риг {name.upper()} (HTTP/1.1 + автоповтор)...", flush=True)
    fetch_file_robust(dl_url, tmp_dl)

    if is_zip:
        ex_dir = f"{LOCAL_RIGS}/{name}_unpacked"
        os.makedirs(ex_dir, exist_ok=True)
        with zipfile.ZipFile(tmp_dl, "r") as zf:
            zf.extractall(ex_dir)
        blends = []
        for root, _, files in os.walk(ex_dir):
            for fn in files:
                if fn.lower().endswith(".blend") and not fn.startswith("."):
                    fp = os.path.join(root, fn)
                    blends.append((os.path.getsize(fp), fp))
        assert blends, f"❌ В архиве {name} не найден .blend файл!"
        blends.sort(reverse=True)
        shutil.copy2(blends[0][1], local_blend)
        os.remove(tmp_dl)
    else:
        shutil.move(tmp_dl, local_blend)

    verify_blend_magic(local_blend)
    mb = os.path.getsize(local_blend) / (1024 * 1024)
    print(f"💾 Сохраняю {name}.blend ({mb:.1f} MB) навсегда на Google Диск...", flush=True)
    shutil.copy2(local_blend, drive_blend)
    print(f"✅ Готово: rigs_studio/{name}.blend ({mb:.1f} MB)", flush=True)
    return local_blend

rain_blend = download_studio_rig("rain", [
    "https://studio.blender.org/characters/rain/v4/",
    "https://studio.blender.org/characters/rain/v3/",
    "https://studio.blender.org/characters/rain/",
])
snow_blend = download_studio_rig("snow", [
    "https://studio.blender.org/characters/snow/v4/",
    "https://studio.blender.org/characters/snow/v3/",
    "https://studio.blender.org/characters/snow/",
])
print("\n🎉 Оба студийных Pixar-рига (Rain и Snow) готовы и сохранены на Диск!", flush=True)
'''.strip()

CELL4_CODE = r'''
#@title 4️⃣ Анализ костей/материалов + студийные Pixar-портреты в Blender 5.2 Cycles GPU (~40 сек)
import os, subprocess
from PIL import Image, ImageDraw
from IPython.display import display

RIGS_DIR = "/content/drive/MyDrive/NeOtvechat_3D_Studio/rigs_studio"
LOCAL_RIGS = "/content/rigs_studio"
SCRIPT = "/content/pixar-3d-studio/engine/inspect_studio_rigs.py"

for name in ("rain", "snow"):
    blend_p = f"{LOCAL_RIGS}/{name}.blend"
    print(f"\n🎬 Запускаю Blender Cycles GPU для {name.upper()}...", flush=True)
    cmd = [
        "/usr/local/bin/blender", "-b", "--enable-autoexec", blend_p,
        "--python-exit-code", "1",
        "-P", SCRIPT, "--",
        "--name", name,
        "--out-dir", RIGS_DIR,
        "--samples-full", "32",
        "--samples-face", "48",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        tail.append(line)
        if len(tail) > 50:
            tail.pop(0)
        if any(k in line for k in ("===", "[Cycles]", "Saved", "Bounds", "Rendering", "✅", "Error", "Traceback", "Exception")):
            print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        print("".join(tail), flush=True)
        raise RuntimeError(f"❌ Ошибка Blender при рендере {name} (код {rc}). Напиши мне «проверь ошибку»!")

# Собираем единую красивую карточку для сравнения
panels = []
for name, label in [("RAIN", "RAIN (Studio Base -> Zoey)"), ("SNOW", "SNOW (Studio Base -> Max)")]:
    p_full = Image.open(f"{RIGS_DIR}/{name}_FULL.png").convert("RGB").resize((420, 630), Image.LANCZOS)
    p_face = Image.open(f"{RIGS_DIR}/{name}_FACE.png").convert("RGB").resize((630, 630), Image.LANCZOS)
    panels.append((label, p_full, p_face))

W = 420 + 630 + 36
H = 630 * 2 + 96
sheet = Image.new("RGB", (W, H), (16, 18, 28))
draw = ImageDraw.Draw(sheet)
for idx, (label, pf, pfc) in enumerate(panels):
    y0 = 12 + idx * (630 + 42)
    draw.text((16, y0), label, fill=(240, 244, 255))
    sheet.paste(pf, (12, y0 + 24))
    sheet.paste(pfc, (12 + 420 + 12, y0 + 24))

preview_out = f"{RIGS_DIR}/STUDIO_RIGS_PREVIEW.png"
sheet.save(preview_out, optimize=True)
print(f"\n🎉🎉🎉 ВСЁ ГОТОВО! Студийное превью сохранено: {preview_out}", flush=True)
print("👉 Напиши мне в чат «готово» — я посмотрю их кости/материалы и сразу перекрашу и переодену их в Зои и Макса!", flush=True)
display(sheet.resize((W // 2, H // 2), Image.LANCZOS))
'''.strip()

for name, src in [("CELL1", CELL1_CODE), ("CELL2", CELL2_CODE), ("CELL3", CELL3_CODE), ("CELL4", CELL4_CODE)]:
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
    "cells": [md_cell(CELL0_MD), code_cell(CELL1_CODE), code_cell(CELL2_CODE), code_cell(CELL3_CODE), code_cell(CELL4_CODE)]
}

out_nb = "/home/antigravity/pixar-3d-studio/notebooks/05_Setup_Pixar_Studio_Rigs.ipynb"
with open(out_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print("Generated:", out_nb)
