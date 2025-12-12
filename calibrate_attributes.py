#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Калибратор атрибутов.

1) Берёт калибровочное лицо из assets/calibration_face.png.
2) Находит bbox лица (по Mediapipe FaceDetection).
3) По очереди показывает ВСЕ PNG из:
      assets/beards
      assets/kokoshniks
      assets/hats
   для каждого типа (beard, kokoshnik, hat).
4) Ты мышкой двигаешь атрибут, +/- меняешь масштаб, [ ] — наклон.
5) Нажимаешь 's' — скрипт САМ считает:
      width_k, dx, dy, angle_deg
   относительно текущего лица и записывает в assets/attribute_params.json.

Управление:
  ЛКМ        — тянуть атрибут
  '+'/'='    — увеличить
  '-'        — уменьшить
  '[' / ']'  — поворот влево / вправо
  's'        — сохранить параметры и перейти к следующему атрибуту
  'n'        — пропустить атрибут без сохранения
  'Esc'      — завершить (данные, уже сохранённые в JSON, не теряются)
"""

import os
import json
from typing import Tuple, List

import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
import mediapipe as mp


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

CALIB_FACE_PATH = os.path.join(ASSETS_DIR, "calibration_face.png")
ATTR_PARAMS_JSON = os.path.join(ASSETS_DIR, "attribute_params.json")

BEARDS_DIR = os.path.join(ASSETS_DIR, "beards")
KOKOSHNIKS_DIR = os.path.join(ASSETS_DIR, "kokoshniks")
HATS_DIR = os.path.join(ASSETS_DIR, "hats")


def list_png_files(directory: str) -> List[str]:
    files = []
    if os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            if os.path.isfile(path) and name.lower().endswith(".png"):
                files.append(path)
    return files


def detect_face_bbox(image_pil: Image.Image) -> Tuple[int, int, int, int]:
    """Простой bbox лица на калибровочном изображении (FaceDetection)."""
    img_rgb = np.array(image_pil.convert("RGB"))
    h, w, _ = img_rgb.shape

    mp_face_detection = mp.solutions.face_detection
    with mp_face_detection.FaceDetection(model_selection=1,
                                         min_detection_confidence=0.5) as fd:
        res = fd.process(img_rgb)
        if not res.detections:
            raise RuntimeError("Mediapipe не нашёл лицо на calibration_face.png")
        bbox = res.detections[0].location_data.relative_bounding_box
        x_min = int(bbox.xmin * w)
        y_min = int(bbox.ymin * h)
        width = int(bbox.width * w)
        height = int(bbox.height * h)
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        width = max(1, min(width, w - x_min))
        height = max(1, min(height, h - y_min))
        return x_min, y_min, width, height


class AttributeCalibrator:
    def __init__(self):
        if not os.path.isfile(CALIB_FACE_PATH):
            raise SystemExit(
                f"Не найден калибровочный портрет: {CALIB_FACE_PATH}\n"
                "Положи туда картинку лица под именем calibration_face.png"
            )

        self.face_img = Image.open(CALIB_FACE_PATH).convert("RGBA")
        self.face_w, self.face_h = self.face_img.size
        self.face_x, self.face_y, self.face_bw, self.face_bh = detect_face_bbox(self.face_img)

        # Собираем все атрибуты
        self.attributes = []  # список (type, full_path)
        for t, d in (("beard", BEARDS_DIR),
                     ("kokoshnik", KOKOSHNIKS_DIR),
                     ("hat", HATS_DIR)):
            for p in list_png_files(d):
                self.attributes.append((t, p))

        if not self.attributes:
            raise SystemExit("Не найдено ни одного PNG в папках beards/kokoshniks/hats")

        # Загружаем существующий JSON (если есть)
        self.params = {}
        if os.path.isfile(ATTR_PARAMS_JSON):
            with open(ATTR_PARAMS_JSON, "r", encoding="utf-8") as f:
                self.params = json.load(f)


        # Текущее состояние
        self.index = 0
        self.attr_type = None
        self.attr_path = None
        self.attr_orig = None
        self.scale = 1.0
        self.angle_deg = 0.0
        self.attr_x = 0
        self.attr_y = 0

        # Tkinter UI
        self.root = tk.Tk()
        self.root.title("Калибровка атрибутов")

        self.canvas = tk.Canvas(self.root, width=self.face_w, height=self.face_h)
        self.canvas.pack()

        self.face_tk = ImageTk.PhotoImage(self.face_img)
        self.canvas.create_image(0, 0, anchor="nw", image=self.face_tk)

        # рисуем рамку вокруг bbox лица
        self.canvas.create_rectangle(
            self.face_x, self.face_y,
            self.face_x + self.face_bw, self.face_y + self.face_bh,
            outline="red", width=2
        )

        self.attr_img_trans = None
        self.attr_tk = None
        self.canvas_item = None

        # drag state
        self.dragging = False
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.attr_start_x = 0
        self.attr_start_y = 0

        # бинды
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.root.bind("<Key-plus>", self.on_zoom_in)
        self.root.bind("<Key-equal>", self.on_zoom_in)
        self.root.bind("<Key-minus>", self.on_zoom_out)
        self.root.bind("[", self.on_rotate_left)
        self.root.bind("]", self.on_rotate_right)

        self.root.bind("<Key-s>", self.on_save_and_next)
        self.root.bind("<Key-n>", self.on_skip_and_next)
        self.root.bind("<Key-Escape>", self.on_exit)

        self.load_current_attribute()
        self.root.mainloop()

    # ---------- работа с атрибутом ----------

    def load_current_attribute(self):
        if self.index >= len(self.attributes):
            self.finish_and_exit()
            return

        self.attr_type, self.attr_path = self.attributes[self.index]
        print(f"\nКалибруем [{self.index + 1}/{len(self.attributes)}] {self.attr_type}: {self.attr_path}")
        self.attr_orig = Image.open(self.attr_path).convert("RGBA")

        # начальный масштаб: ширина ≈ ширине лица
        self.scale = self.face_bw / self.attr_orig.width
        self.angle_deg = 0.0

        # применяем масштаб/поворот
        self.apply_transform()
        # стартовая позиция — в районе "разумного" anchor
        self.init_position()
        self.draw_attr()

    def apply_transform(self):
        w0, h0 = self.attr_orig.size
        new_w = max(1, int(w0 * self.scale))
        new_h = max(1, int(h0 * self.scale))
        scaled = self.attr_orig.resize((new_w, new_h), Image.LANCZOS)

        rotated = scaled.rotate(self.angle_deg, expand=True, resample=Image.BICUBIC)
        self.attr_img_trans = rotated
        self.attr_tk = ImageTk.PhotoImage(self.attr_img_trans)

    def init_position(self):
        # anchor как в рантайм-коде (по bbox)
        if self.attr_type == "beard":
            anchor_x = self.face_x + self.face_bw / 2.0
            anchor_y = self.face_y + self.face_bh * 0.65
        else:
            anchor_x = self.face_x + self.face_bw / 2.0
            anchor_y = self.face_y - self.face_bh * 0.15

        w = self.attr_img_trans.width
        h = self.attr_img_trans.height

        self.attr_x = int(anchor_x - w / 2.0)
        self.attr_y = int(anchor_y - h / 2.0)

    def draw_attr(self):
        if self.canvas_item is None:
            self.canvas_item = self.canvas.create_image(
                self.attr_x, self.attr_y, anchor="nw", image=self.attr_tk
            )
        else:
            self.canvas.coords(self.canvas_item, self.attr_x, self.attr_y)
            self.canvas.itemconfigure(self.canvas_item, image=self.attr_tk)

    # ---------- мышь ----------

    def on_press(self, event):
        self.dragging = True
        self.drag_start_x = event.x
        self.drag_start_y = event.y
        self.attr_start_x = self.attr_x
        self.attr_start_y = self.attr_y


    def on_motion(self, event):
        if not self.dragging:
            return
        dx = event.x - self.drag_start_x
        dy = event.y - self.drag_start_y
        self.attr_x = self.attr_start_x + dx
        self.attr_y = self.attr_start_y + dy
        self.draw_attr()

    def on_release(self, event):
        self.dragging = False

    # ---------- масштаб ----------

    def on_zoom_in(self, event=None):
        self.scale *= 1.05
        self.apply_transform()
        self.draw_attr()

    def on_zoom_out(self, event=None):
        self.scale /= 1.05
        self.apply_transform()
        self.draw_attr()

    # ---------- поворот ----------

    def on_rotate_left(self, event=None):
        self.angle_deg -= 3.0
        self.apply_transform()
        self.draw_attr()

    def on_rotate_right(self, event=None):
        self.angle_deg += 3.0
        self.apply_transform()
        self.draw_attr()

    # ---------- вычисление параметров (width_k, dx, dy, angle_deg) ----------

    def compute_params(self):
        # anchor — как в add_attribute_for_face
        if self.attr_type == "beard":
            anchor_x = self.face_x + self.face_bw / 2.0
            anchor_y = self.face_y + self.face_bh * 0.65
        else:
            anchor_x = self.face_x + self.face_bw / 2.0
            anchor_y = self.face_y - self.face_bh * 0.15

        face_w = float(self.face_bw)
        face_h = float(self.face_bh)

        # ширина ДО поворота = self.attr_orig.width * self.scale
        width_before_rot = self.attr_orig.width * self.scale
        width_k = width_before_rot / face_w

        # центр атрибута в картинке
        w = float(self.attr_img_trans.width)
        h = float(self.attr_img_trans.height)
        center_x = self.attr_x + w / 2.0
        center_y = self.attr_y + h / 2.0

        dx = (center_x - anchor_x) / face_w
        dy = (center_y - anchor_y) / face_h

        return width_k, dx, dy, self.angle_deg

    # ---------- сохранение / переход ----------

    def on_save_and_next(self, event=None):
        width_k, dx, dy, angle_deg = self.compute_params()
        print("== Параметры калибровки ==")
        print(f"width_k = {width_k:.4f}, dx = {dx:.4f}, dy = {dy:.4f}, angle_deg = {angle_deg:.2f}")

        rel_key = os.path.relpath(self.attr_path, ASSETS_DIR).replace("\\", "/")

        self.params[rel_key] = {
            "type": self.attr_type,
            "width_k": width_k,
            "dx": dx,
            "dy": dy,
            "angle_deg": angle_deg,
        }

        self.index += 1
        if self.index >= len(self.attributes):
            self.finish_and_exit()
        else:
            self.load_current_attribute()
            self.draw_attr()

    def on_skip_and_next(self, event=None):
        print("Пропускаем без сохранения.")
        self.index += 1
        if self.index >= len(self.attributes):
            self.finish_and_exit()
        else:
            self.load_current_attribute()
            self.draw_attr()

    def on_exit(self, event=None):
        self.finish_and_exit()

    def finish_and_exit(self):
        os.makedirs(os.path.dirname(ATTR_PARAMS_JSON), exist_ok=True)
        with open(ATTR_PARAMS_JSON, "w", encoding="utf-8") as f:
            json.dump(self.params, f, ensure_ascii=False, indent=2)
        print(f"\nКалибровка завершена, файл параметров записан в {ATTR_PARAMS_JSON}")
        self.root.destroy()


if __name__ == "__main__":
    AttributeCalibrator()
