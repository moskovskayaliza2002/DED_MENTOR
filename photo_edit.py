#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Скрипт:
1) Загружает входное изображение с одним или несколькими людьми.
2) Детектирует лица (Mediapipe).
3) Для каждого лица накладывает случайный атрибут (борода / кокошник / шапка).
4) Накладывает рамку поверх картинки.
5) Добавляет крупный стикер-робота с белой обводкой, стараясь минимально перекрывать людей.
6) Сохраняет итоговое PNG.
7) Создаёт GIF-анимацию с падающим снегом поверх итогового изображения.

Запуск:
    python script.py --input input.png --out_image output.png --out_gif output.gif

При необходимости можно изменить пути к папкам в константах ниже.
"""

import os
import random
import argparse
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw
import cv2
import mediapipe as mp
import os
import json
import math
# Добавьте в начало скрипта
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
ATTR_PARAMS_JSON = os.path.join(ASSETS_DIR, "attribute_params.json")

# ==========================
# НАСТРОЙКИ ПУТЕЙ К РЕСУРСАМ
# ==========================

BEARDS_DIR = os.path.join(ASSETS_DIR, "beards")
KOKOSHNIKS_DIR = os.path.join(ASSETS_DIR, "kokoshniks")
HATS_DIR = os.path.join(ASSETS_DIR, "hats")
FRAMES_DIR = os.path.join(ASSETS_DIR, "frames")
ROBOTS_DIR = os.path.join(ASSETS_DIR, "robots")

# Вероятности выбора типа атрибута (можно поменять)
ATTRIBUTE_TYPES = ["beard", "kokoshnik", "hat"]
ATTRIBUTE_DIRS = {
    "beard": BEARDS_DIR,
    "kokoshnik": KOKOSHNIKS_DIR,
    "hat": HATS_DIR,
}

# Параметры робота
ROBOT_WIDTH_FRACTION = 0.35  # ширина робота относительно ширины исходного изображения
ROBOT_OUTLINE_THICKNESS = 6  # в пикселях

# Параметры снега
SNOW_FRAMES = 20
SNOW_FLAKES = 150
SNOW_FLAKE_RADIUS_RANGE = (2, 5)
SNOW_FALL_SPEED = 10  # пикселей на кадр
SNOW_FRAME_DURATION_MS = 100  # длительность кадра в GIF


# ==========================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==========================
def load_attribute_params() -> dict:
    """Загружает параметры атрибутов из JSON, если он есть."""
    if not os.path.isfile(ATTR_PARAMS_JSON):
        print(f"[INFO] Файл параметров атрибутов не найден: {ATTR_PARAMS_JSON}")
        return {}
    try:
        with open(ATTR_PARAMS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"[INFO] Загружено параметров атрибутов: {len(data)}")
        return data
    except Exception as e:
        print(f"[WARN] Не удалось прочитать {ATTR_PARAMS_JSON}: {e}")
        return {}

# Глобальный словарь параметров. Ключ — путь к PNG относительно ASSETS_DIR
ATTRIBUTE_PARAMS = load_attribute_params()

def list_png_files(directory: str) -> List[str]:
    files = []
    if os.path.isdir(directory):
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if os.path.isfile(path) and name.lower().endswith(".png"):
                files.append(path)
    return files


def load_random_png(directory: str) -> Image.Image:
    files = list_png_files(directory)
    if not files:
        raise RuntimeError(f"В каталоге '{directory}' не найдено ни одного PNG-файла.")
    path = random.choice(files)
    img = Image.open(path).convert("RGBA")
    return img

def load_random_png_with_key(directory: str) -> Tuple[Image.Image, str]:
    """
    Возвращает:
        img:   PIL.Image (RGBA)
        key:   путь к PNG относительно ASSETS_DIR (для поиска в JSON).
    """
    files = list_png_files(directory)
    if not files:
        raise RuntimeError(f"В каталоге '{directory}' не найдено ни одного PNG-файла.")
    path = random.choice(files)
    img = Image.open(path).convert("RGBA")
    rel = os.path.relpath(path, ASSETS_DIR).replace("\\", "/")
    return img, rel

def compute_effective_roll(face_roll_deg: float) -> float:
    """
    Преобразует наклон головы из Mediapipe в «аккуратный» угол для масок.

    - Маленький наклон (|roll| < 5°) считаем шумом -> 0.
    - Ограничиваем по модулю, чтобы сильный наклон не ломал картинку.
    - Чуть уменьшаем эффект (коэфф. k < 1), чтобы маски не казались
      «перекошенными» сильнее, чем сама голова на фото.
    """
    # 1. отбрасываем шум
    if abs(face_roll_deg) < 5.0:
        return 0.0

    # 2. ограничиваем максимум по модулю
    max_roll = 25.0  # при желании можно изменить
    clamped = max(-max_roll, min(max_roll, face_roll_deg))

    # 3. ослабляем, чтобы маски чуть мягче повторяли наклон головы
    k = 0.7  # 0.5–0.8 обычно выглядят хорошо
    return k * clamped

def detect_faces_mediapipe(image_rgb: np.ndarray):
    """
    Детектирует лица с помощью Mediapipe FaceDetection.
    Возвращает список словарей:
      {
        "rect": (x, y, w, h),   # bbox лица
        "roll_deg": roll_deg,   # угол поворота головы (в градусах, >0 — левый глаз выше правого)
      }
    """
    mp_face_detection = mp.solutions.face_detection
    faces = []

    with mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
    ) as face_detection:
        results = face_detection.process(image_rgb)

        if not results.detections:
            return []

        h, w, _ = image_rgb.shape

        for det in results.detections:
            bbox = det.location_data.relative_bounding_box
            x_min = int(bbox.xmin * w)
            y_min = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            x_min = max(0, x_min)
            y_min = max(0, y_min)
            width = max(1, min(width, w - x_min))
            height = max(1, min(height, h - y_min))

            # roll головы по глазным ключевым точкам
            keypoints = det.location_data.relative_keypoints
            if len(keypoints) >= 2:
                # 0 — правый глаз, 1 — левый глаз
                right_eye = keypoints[0]
                left_eye = keypoints[1]
                dx = (left_eye.x - right_eye.x) * w
                dy = (left_eye.y - right_eye.y) * h
                roll_rad = math.atan2(dy, dx)
                roll_deg = math.degrees(roll_rad)
            else:
                roll_deg = 0.0

            faces.append({
                "rect": (x_min, y_min, width, height),
                "roll_deg": roll_deg,
            })

    return faces


def paste_png_onto(base: Image.Image, overlay: Image.Image, position: Tuple[int, int]) -> Image.Image:
    """
    Альфа-композиция overlay поверх base в указанной позиции (левый верхний угол).
    base и overlay — RGBA.
    """
    x, y = position
    temp = Image.new("RGBA", base.size, (0, 0, 0, 0))
    temp.paste(overlay, (x, y), overlay)
    result = Image.alpha_composite(base, temp)
    return result


def add_attribute_for_face(
    base: Image.Image,
    face_rect: Tuple[int, int, int, int],
    attribute_type: str,
    face_roll_deg: float = 0.0,
) -> Image.Image:
    """
    Накладывает случайный атрибут (борода / кокошник / шапка) на лицо,
    используя матрицу трансформации вида T * R * S:

      S: масштаб по ширине лица (width_k),
      R: поворот на угол angle_deg + face_roll_deg вокруг центра атрибута,
      T: перенос так, чтобы центр атрибута оказался в anchor + (dx * w_face, dy * h_face).

    Параметры width_k, dx, dy, angle_deg берутся из attribute_params.json
    для конкретного PNG-атрибута. Если их нет — используются адекватные дефолты.
    """
    attr_dir = ATTRIBUTE_DIRS[attribute_type]
    attr_img, attr_key = load_random_png_with_key(attr_dir)  # картинка + ключ для JSON

    # bbox лица
    x, y, w, h = face_rect
    img_w, img_h = base.size

    # Параметры из JSON
    params = ATTRIBUTE_PARAMS.get(attr_key, None)

    if params is not None:
        width_k   = float(params.get("width_k", 1.2))
        dx        = float(params.get("dx", 0.0))
        dy        = float(params.get("dy", 0.0))
        angle_deg = float(params.get("angle_deg", 0.0))
    else:
        # Дефолты, если атрибут ещё не калиброван
        if attribute_type == "beard":
            width_k   = 1.15
            dx, dy    = 0.0, 0.10
            angle_deg = 0.0
        else:
            width_k   = 1.25
            dx, dy    = 0.0, -0.20
            angle_deg = 0.0

    # --- Опорная точка (anchor) на лице ---
    if attribute_type == "beard":
        anchor_x = x + w / 2.0
        anchor_y = y + h * 0.65   # ближе к подбородку
    else:
        anchor_x = x + w / 2.0
        anchor_y = y - h * 0.15   # чуть над верхней границей лица

    face_w = float(w)
    face_h = float(h)

    # --- S: масштаб ---
    target_width = int(width_k * face_w)
    aspect = attr_img.height / attr_img.width
    target_height = int(target_width * aspect)
    attr_scaled = attr_img.resize((target_width, target_height), Image.LANCZOS)

    # --- R: поворот вокруг центра (expand=True) ---
    # Суммарный угол = угол из калибратора + наклон головы
    eff_roll = compute_effective_roll(face_roll_deg)

    # Pillow.rotate: положительный угол — против часовой стрелки, а наш roll
    # по знаку противоположен (из-за системы координат с y вниз),
    # поэтому вычитаем:
    total_angle = angle_deg - eff_roll

    attr_rotated = attr_scaled.rotate(total_angle, expand=True, resample=Image.BICUBIC)
    rot_w, rot_h = attr_rotated.size

    # --- T: перенос ---
    center_x = anchor_x + dx * face_w
    center_y = anchor_y + dy * face_h

    attr_x = int(center_x - rot_w / 2.0)
    attr_y = int(center_y - rot_h / 2.0)

    # Немного ограничим выход за пределы картинки
    attr_x = max(-rot_w // 2, min(attr_x, img_w))
    attr_y = max(-rot_h // 2, min(attr_y, img_h))

    base = paste_png_onto(base, attr_rotated, (attr_x, attr_y))
    return base

def apply_frame(base: Image.Image, frame_dir: str) -> Image.Image:
    """
    Накладывает рамку поверх изображения.
    Рамка масштабируется под размер base.
    """
    frame_img, _ = load_random_png_with_key(frame_dir)
    frame_resized = frame_img.resize(base.size, Image.LANCZOS)
    result = Image.alpha_composite(base, frame_resized)
    return result


def create_robot_with_outline(robot_img: Image.Image, outline_thickness: int) -> Image.Image:
    """
    Делает белую обводку по контуру робота (как у стикеров).
    Использует морфологическое расширение маски через OpenCV.
    """
    robot_rgba = robot_img.convert("RGBA")
    arr = np.array(robot_rgba)

    # Альфа-канал
    alpha = arr[:, :, 3]

    # Бинарная маска
    _, mask = cv2.threshold(alpha, 1, 255, cv2.THRESH_BINARY)

    # Расширяем маску для обводки
    kernel_size = max(1, outline_thickness)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(mask, kernel, iterations=1)

    # Обводка = dilated - original
    outline_mask = cv2.subtract(dilated, mask)

    h, w = alpha.shape
    outline_rgba = np.zeros((h, w, 4), dtype=np.uint8)


    # Белый цвет на обводке
    outline_rgba[:, :, 0] = 255
    outline_rgba[:, :, 1] = 255
    outline_rgba[:, :, 2] = 255
    outline_rgba[:, :, 3] = outline_mask

    outline_img = Image.fromarray(outline_rgba, mode="RGBA")

    # Сначала обводка, затем оригинальный робот
    sticker_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sticker_canvas = Image.alpha_composite(sticker_canvas, outline_img)
    sticker_canvas = Image.alpha_composite(sticker_canvas, robot_rgba)

    return sticker_canvas


def rectangles_overlap_area(r1: Tuple[int, int, int, int], r2: Tuple[int, int, int, int]) -> int:
    """
    Площадь пересечения двух прямоугольников.
    r = (x, y, w, h)
    """
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2

    left = max(x1, x2)
    top = max(y1, y2)
    right = min(x1 + w1, x2 + w2)
    bottom = min(y1 + h1, y2 + h2)

    if right <= left or bottom <= top:
        return 0
    return (right - left) * (bottom - top)


def choose_robot_position(
    image_size: Tuple[int, int],
    robot_size: Tuple[int, int],
    face_rects: List[Tuple[int, int, int, int]],
) -> Tuple[int, int]:
    """
    Выбирает позицию для робота (левый верхний угол), стараясь минимизировать
    перекрытие с лицами.
    """
    img_w, img_h = image_size
    robot_w, robot_h = robot_size

    # Кандидатные позиции: углы и низ по центру
    candidates = [
        (0, 0),
        (img_w - robot_w, 0),
        (0, img_h - robot_h),
        (img_w - robot_w, img_h - robot_h),
        (img_w // 2 - robot_w // 2, img_h - robot_h),
    ]

    # Корректируем, чтобы робот не вылезал за границы
    valid_candidates = []
    for x, y in candidates:
        x_clamped = min(max(0, x), max(0, img_w - robot_w))
        y_clamped = min(max(0, y), max(0, img_h - robot_h))
        valid_candidates.append((x_clamped, y_clamped))

    best_pos = valid_candidates[0]
    best_overlap = None

    for cx, cy in valid_candidates:
        robot_rect = (cx, cy, robot_w, robot_h)
        overlap_sum = 0
        for face in face_rects:
            overlap_sum += rectangles_overlap_area(robot_rect, face)

        if best_overlap is None or overlap_sum < best_overlap:
            best_overlap = overlap_sum
            best_pos = (cx, cy)

    return best_pos


def add_robot_sticker(
    base: Image.Image,
    face_rects: List[Tuple[int, int, int, int]]
) -> Image.Image:
    """
    Добавляет крупный стикер-робота с белой обводкой, стараясь минимально
    перекрывать лица.
    """
    robot_img, _ = load_random_png_with_key(ROBOTS_DIR)

    img_w, img_h = base.size
    target_robot_w = int(img_w * ROBOT_WIDTH_FRACTION)
    aspect = robot_img.height / robot_img.width
    target_robot_h = int(target_robot_w * aspect)

    robot_resized = robot_img.resize((target_robot_w, target_robot_h), Image.LANCZOS)

    robot_with_outline = create_robot_with_outline(robot_resized, ROBOT_OUTLINE_THICKNESS)

    position = choose_robot_position((img_w, img_h), (target_robot_w, target_robot_h), face_rects)

    base = paste_png_onto(base, robot_with_outline, position)
    return base


def generate_snow_gif(base: Image.Image, out_gif_path: str) -> None:
    """
    Создаёт GIF, в котором поверх base падает снег.
    Снег — белые кружочки, движущиеся вниз.
    """
    base_rgba = base.convert("RGBA")
    img_w, img_h = base_rgba.size

    rng = np.random.default_rng()

    # Генерируем снегопад: начальные позиции и радиусы снежинок
    flake_x = rng.integers(0, img_w, size=SNOW_FLAKES)
    flake_y = rng.integers(-img_h, 0, size=SNOW_FLAKES)
    flake_r = rng.integers(SNOW_FLAKE_RADIUS_RANGE[0], SNOW_FLAKE_RADIUS_RANGE[1] + 1, size=SNOW_FLAKES)

    frames = []

    for frame_idx in range(SNOW_FRAMES):
        frame = base_rgba.copy()
        draw = ImageDraw.Draw(frame)

        # Смещаем снежинки вниз
        current_y = flake_y + frame_idx * SNOW_FALL_SPEED
        current_y = current_y % (img_h + SNOW_FALL_SPEED) - SNOW_FALL_SPEED

        for i in range(SNOW_FLAKES):
            x = int(flake_x[i])
            y = int(current_y[i])
            r = int(flake_r[i])


            # Рисуем белый кружок
            left = x - r
            top = y - r
            right = x + r
            bottom = y + r
            draw.ellipse((left, top, right, bottom), fill=(255, 255, 255, 255))

        frames.append(frame)

    # Сохраняем GIF
    frames[0].save(
        out_gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=SNOW_FRAME_DURATION_MS,
        loop=0,
        disposal=2,
    )


# ==========================
# ОСНОВНОЙ ПАЙПЛАЙН
# ==========================

def process_image(input_path: str, out_image_path: str, out_gif_path: str) -> None:
    # Загружаем исходное изображение
    base_img = Image.open(input_path).convert("RGBA")
    base_rgb_np = np.array(base_img.convert("RGB"))

    # 1. Детекция лиц (bbox + roll головы)
    face_infos = detect_faces_mediapipe(base_rgb_np)

    # 2. Наложение атрибутов
    for info in face_infos:
        face_rect = info["rect"]
        face_roll_deg = info.get("roll_deg", 0.0)
        attr_type = random.choice(ATTRIBUTE_TYPES)
        base_img = add_attribute_for_face(base_img, face_rect, attr_type, face_roll_deg)

    # 3. Накладываем рамку
    base_img = apply_frame(base_img, FRAMES_DIR)

    # 4. Добавляем робота
    face_rects = [info["rect"] for info in face_infos]
    base_img = add_robot_sticker(base_img, face_rects)

    # 5. Сохраняем итоговое PNG
    base_img.save(out_image_path, format="PNG")

    # 6. Создаём GIF с падающим снегом
    generate_snow_gif(base_img, out_gif_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Добавление атрибутов, рамки, робота и снега к изображению.")
    parser.add_argument("--input", required=True, help="Путь к входному изображению.")
    parser.add_argument("--out_image", default="output/out.png", help="Путь для сохранения итогового PNG.")
    parser.add_argument("--out_gif", default="output/out.gif", help="Путь для сохранения GIF с падающим снегом.")

    args = parser.parse_args()

    process_image(args.input, args.out_image, args.out_gif)


if __name__ == "__main__":
    main()
