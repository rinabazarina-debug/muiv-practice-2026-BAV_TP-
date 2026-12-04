"""Общий интерфейс для заданий 2–4."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk, colorchooser, messagebox
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from dataset import df

STUDENT_ID = "70220207"
MARKER_STYLE_NUMBER = 2
# В таблице индивидуальных маркеров варианту 2 соответствует шестиугольник.
MARKER = "h"
DEFAULT_CMAP = "plasma"
DEFAULT_BRUSH_WIDTH = 6
# ID: последние шесть цифр 220207; RGB = (22, 2, 7).
DEFAULT_BRUSH_RGB = (22, 2, 7)
DEFAULT_BRUSH_HEX = "#160207"

CATEGORICAL = [
    "Country", "Region", "Water Source Type", "Water Treatment Method"
]
IDENTIFIERS = ["Unnamed: 0"]


def numeric_columns():
    return [c for c in df.select_dtypes(include="number").columns
            if c not in IDENTIFIERS]


def categorical_columns():
    return [c for c in CATEGORICAL if c in df.columns]


def is_numeric(col):
    return col in numeric_columns()


def is_categorical(col):
    return col in categorical_columns()


def _factorize(series):
    codes, labels = pd.factorize(series.astype("string").fillna("(нет данных)"))
    return codes, [str(x) for x in labels]


class VisualApp:
    def __init__(self, mode="visual"):
        self.mode = mode
        self.root = tk.Tk()
        self.root.title({
            "scatter": "Первичная визуализация данных",
            "visual": "Улучшенная визуализация данных",
            "draw": "Модификация визуализаций данных"
        }.get(mode, "Визуализация данных"))
        self.root.geometry("1180x760")
        self.x_col = None
        self.y_col = None
        self.draw_mode = False
        self.brush_color = DEFAULT_BRUSH_HEX
        self.brush_width = DEFAULT_BRUSH_WIDTH
        self.is_drawing = False
        self.current_stroke = []
        self.strokes = []
        self.stroke_artists = []
        self._build_ui()
        self._initial_selection()
        self.render()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text="Цветовая схема:").pack(side=tk.LEFT)
        self.cmap_var = tk.StringVar(value=DEFAULT_CMAP)
        self.cmap_box = ttk.Combobox(
            top, textvariable=self.cmap_var, state="readonly", width=18,
            values=[
                "viridis", "plasma", "inferno", "magma", "cividis", "Greys",
                "Purples", "Blues", "Greens", "Oranges", "Reds", "YlOrBr",
                "YlOrRd", "OrRd", "PuRd", "RdPu", "BuPu", "GnBu", "PuBu",
                "YlGnBu", "PuBuGn", "BuGn", "YlGn", "binary", "gist_yarg",
                "spring", "summer", "autumn", "winter"
            ])
        self.cmap_box.pack(side=tk.LEFT, padx=6)
        self.cmap_box.bind("<<ComboboxSelected>>", lambda e: self.render())

        if self.mode == "draw":
            self.draw_button = ttk.Button(top, text="Рисование", command=self.toggle_draw)
            self.draw_button.pack(side=tk.LEFT, padx=(18, 4))
            ttk.Label(top, text="Толщина:").pack(side=tk.LEFT, padx=(8, 2))
            self.width_var = tk.IntVar(value=self.brush_width)
            ttk.Spinbox(top, from_=1, to=40, width=5, textvariable=self.width_var,
                        command=self._set_width).pack(side=tk.LEFT)
            self.color_button = tk.Button(top, text="Цвет", bg=self.brush_color,
                                          activebackground=self.brush_color,
                                          command=self.choose_color, width=7)
            self.color_button.pack(side=tk.LEFT, padx=6)
            ttk.Label(top, text="Ctrl+Z — отменить последнюю линию").pack(side=tk.LEFT, padx=8)

        self.body = ttk.Frame(self.root)
        self.body.pack(fill=tk.BOTH, expand=True)
        self.left = ttk.Frame(self.body, padding=5)
        self.left.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(self.left, text="Ось Y", font=("Arial", 10, "bold")).pack(pady=(0, 5))
        self.y_buttons = ttk.Frame(self.left)
        self.y_buttons.pack(fill=tk.Y)

        self.plot_frame = ttk.Frame(self.body)
        self.plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("key_press_event", self._on_key)

        # Работает при любой раскладке (Ctrl+Z и Ctrl+Я)
        self.root.bind_all("<Control-KeyPress>", self._on_ctrl_keypress)

        self.bottom = ttk.Frame(self.root, padding=5)
        self.bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.save_button = ttk.Button(self.bottom, text="Сохранить график", command=self.save_graph)
        self.save_button.pack(side=tk.LEFT, padx=5)
        ttk.Label(self.bottom, text="Ось X:").pack(side=tk.LEFT, padx=(12, 4))
        self.x_buttons = ttk.Frame(self.bottom)
        self.x_buttons.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _initial_selection(self):
        cols = numeric_columns()
        if not cols:
            raise ValueError("В датасете нет числовых колонок для визуализации.")
        self.x_col = cols[0]
        self.y_col = cols[1] if len(cols) > 1 else cols[0]
        available = cols if self.mode == "scatter" else numeric_columns() + categorical_columns()
        for col in available:
            ttk.Button(self.y_buttons, text=col, command=lambda c=col: self.set_column("y", c)).pack(fill=tk.X, pady=1)
            ttk.Button(self.x_buttons, text=col, command=lambda c=col: self.set_column("x", c)).pack(side=tk.LEFT, padx=2)

    def set_column(self, axis, column):
        self.disable_draw()
        if axis == "x":
            self.x_col = column
        else:
            self.y_col = column
        self.render()

    def _style(self):
        self.ax.clear()
        self.ax.grid(True, alpha=0.25)
        self.ax.set_xlabel(self.x_col)
        self.ax.set_ylabel(self.y_col)
        self.fig.tight_layout()

    def render(self):
        self.stroke_artists = []
        self.strokes = []
        self.current_stroke = []
        self.is_drawing = False
        self._style()
        x, y = df[self.x_col], df[self.y_col]
        cmap = self.cmap_var.get() if self.mode != "scatter" else DEFAULT_CMAP

        if self.mode == "scatter":
            self.ax.scatter(x, y, marker=MARKER, alpha=0.65, s=22,
                            color=matplotlib.colormaps[DEFAULT_CMAP](0.62))
            self.ax.set_title("Точечная диаграмма")

        # 1. Одинаковые числовые столбцы -> гистограмма
        elif self.x_col == self.y_col and is_numeric(self.x_col):
            self.ax.hist(x.dropna(), bins=10,
                         color=matplotlib.colormaps[cmap](0.65), edgecolor="black")
            self.ax.set_title("Гистограмма распределения (10 интервалов)")

        # 2. Одинаковые категориальные столбцы -> круговая диаграмма
        elif self.x_col == self.y_col and is_categorical(self.x_col):
            counts = x.fillna("(нет данных)").value_counts()
            colors = matplotlib.colormaps[cmap](np.linspace(0.15, 0.9, len(counts)))
            self.ax.pie(counts.values, labels=counts.index.astype(str), autopct="%1.1f%%",
                        colors=colors, startangle=90)
            self.ax.set_ylabel("")
            self.ax.set_title("Распределение по категориям")

        # 3. Категориальный X и числовой Y -> Boxplot по категориям X
        elif is_categorical(self.x_col) and is_numeric(self.y_col):
            temp = pd.DataFrame({
                "category": x.fillna("(нет данных)"),
                "value": y
            }).dropna(subset=["value"])
            grouped = list(temp.groupby("category", sort=True))
            groups = [g["value"].values for _, g in grouped]
            labels = [str(k) for k, _ in grouped]
            bp = self.ax.boxplot(groups, tick_labels=labels, patch_artist=True)
            colors = matplotlib.colormaps[cmap](np.linspace(0.2, 0.85, len(groups)))
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
            self.ax.set_title(f"Распределение «{self.y_col}» по категориям «{self.x_col}»")
            self.ax.tick_params(axis="x", rotation=30)

        # 4. Числовой X и категориальный Y -> Горизонтальный Boxplot по категориям Y
        elif is_numeric(self.x_col) and is_categorical(self.y_col):
            temp = pd.DataFrame({
                "value": x,
                "category": y.fillna("(нет данных)")
            }).dropna(subset=["value"])
            grouped = list(temp.groupby("category", sort=True))
            groups = [g["value"].values for _, g in grouped]
            labels = [str(k) for k, _ in grouped]
            bp = self.ax.boxplot(groups, tick_labels=labels, vert=False, patch_artist=True)
            colors = matplotlib.colormaps[cmap](np.linspace(0.2, 0.85, len(groups)))
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
            self.ax.set_title(f"Распределение «{self.x_col}» по категориям «{self.y_col}»")

        # 5. Разные категориальные столбцы -> столбчатая диаграмма частот
        elif is_categorical(self.x_col) and is_categorical(self.y_col):
            counts = x.fillna("(нет данных)").value_counts()
            colors = matplotlib.colormaps[cmap](np.linspace(0.15, 0.9, len(counts)))
            self.ax.bar(counts.index.astype(str), counts.values, color=colors)
            self.ax.set_ylabel("Количество записей")
            self.ax.tick_params(axis="x", rotation=35)
