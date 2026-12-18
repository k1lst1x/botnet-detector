"""Рисунки раздела 1 дипломной работы → thesis/figures/*.png.

Запуск: .venv/bin/python thesis/make_figures.py
Числа на рисунке 1.4 взяты из текста раздела 1.5 (источники [@varol2017], [@feng2021twibot20],
[@feng2022twibot22]); остальные рисунки — схемы без данных.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 12, "savefig.dpi": 200})
INK, GREY, ACCENT, ACCENT2, LIGHT = "#222222", "#8a8a8a", "#2f5d8c", "#b5523b", "#eef2f6"


def box(ax, x, y, w, h, text, fc="white", ec=INK, size=12, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            weight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, color=INK, style="-|>", lw=1.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color, lw=lw))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1.1 Автоматизация и координация — две независимые оси
def fig_axes():
    fig, ax = canvas(8.6, 5.6)
    x0, y0, cw, ch = 1.6, 0.6, 3.1, 2.1
    cells = {
        (0, 1): ("Скоординированная кампания\nбез автоматизации\n(тролль-ферма, виртуалы)", LIGHT),
        (1, 1): ("Бот-сеть\n(автоматизированные аккаунты\nпо общему сценарию)", "#f6e3dd"),
        (0, 0): ("Обычный пользователь", "white"),
        (1, 0): ("Одиночный бот\n(спам-бот, новостной бот)", LIGHT),
    }
    for (cx, cy), (text, fc) in cells.items():
        box(ax, x0 + cx * (cw + 0.2), y0 + cy * (ch + 0.2), cw, ch, text, fc=fc, size=12)
    ax.text(x0 + cw + 0.1, 0.15, "Автоматизация аккаунта  →", ha="center", fontsize=12, color=ACCENT)
    ax.text(0.95, y0 + ch + 0.1, "Координация группы  →", rotation=90, va="center", ha="center",
            fontsize=12, color=ACCENT)
    ax.text(x0 + cw / 2, y0 - 0.25, "нет", ha="center", color=GREY)
    ax.text(x0 + cw * 1.5 + 0.2, y0 - 0.25, "да", ha="center", color=GREY)
    ax.text(x0 - 0.2, y0 + ch / 2, "нет", ha="right", va="center", color=GREY)
    ax.text(x0 - 0.2, y0 + ch * 1.5 + 0.2, "да", ha="right", va="center", color=GREY)
    save(fig, "fig1_1_automation_coordination.png")


# 1.2 Классификация методов обнаружения
def fig_taxonomy():
    fig, ax = canvas(12, 4.6)
    box(ax, 4.4, 3.6, 3.2, 0.75, "Методы обнаружения\nботов и бот-сетей", fc=LIGHT, bold=True)
    groups = [
        ("Уровень аккаунта", 0.1, ["Эвристики\n(1.4.1)", "ML на\nпризнаках\n(1.4.2)", "Глубокое\nобучение на\nтексте (1.4.3)"]),
        ("Уровень графа", 5.0, ["Графовые\nметоды и GNN\n(1.4.4)"]),
        ("Уровень группы", 7.9, ["Координаци-\nонный анализ\n(1.4.5)", "Поиск\nаномалий\n(1.4.6)"]),
    ]
    for title, gx, items in groups:
        gw = {3: 4.4, 1: 2.0, 2: 4.0}[len(items)]
        box(ax, gx, 2.3, gw, 0.6, title, bold=True)
        arrow(ax, (6.0, 3.6), (gx + gw / 2, 2.92))
        iw = (gw - 0.1 * (len(items) - 1)) / len(items)
        for i, item in enumerate(items):
            ix = gx + i * (iw + 0.1)
            box(ax, ix, 0.35, iw, 1.2, item, size=11,
                fc="#f6e3dd" if "Координац" in item or "ML" in item else "white")
            arrow(ax, (gx + gw / 2, 2.3), (ix + iw / 2, 1.57))
    ax.text(6.0, 0.0, "цветом выделены подходы, используемые в работе", ha="center", fontsize=10, color=GREY)
    save(fig, "fig1_2_methods.png")


# 1.3 Схема координационного анализа
def fig_coordination():
    import math
    fig, ax = canvas(11, 4.4)
    # шаг 1: двудольный граф аккаунт — объект
    accs = [(0.5, 3.4 - i * 0.62) for i in range(5)]
    objs = [(2.4, 3.2 - i * 0.75) for i in range(4)]
    labels = ["ссылка", "текст", "адресат", "хештег"]
    edges = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 2), (4, 3), (3, 3)]
    for a, o in edges:
        ax.plot([accs[a][0], objs[o][0]], [accs[a][1], objs[o][1]], color=GREY, lw=1)
    for i, (x, y) in enumerate(accs):
        ax.add_patch(plt.Circle((x, y), 0.17, fc=ACCENT2 if i < 3 else ACCENT, ec=INK, zorder=3))
    for (x, y), lab in zip(objs, labels):
        ax.add_patch(plt.Rectangle((x - 0.17, y - 0.17), 0.34, 0.34, fc="white", ec=INK, zorder=3))
        ax.text(x + 0.27, y, lab, va="center", fontsize=10)
    ax.text(1.5, 0.1, "1–2. Двудольный граф\n«аккаунт — объект»", ha="center")
    arrow(ax, (3.5, 2.2), (4.3, 2.2), lw=1.5)
    # шаг 2-3: проекция аккаунт — аккаунт с порогом
    cx, cy, r = 5.7, 2.2, 1.1
    pos = [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in (1.9, 3.0, 4.2, 5.4, 0.4)]
    strong = [(0, 1), (1, 2), (0, 2)]
    weak = [(2, 3), (3, 4)]
    for a, b in strong:
        ax.plot(*zip(pos[a], pos[b]), color=INK, lw=2.5)
    for a, b in weak:
        ax.plot(*zip(pos[a], pos[b]), color=GREY, lw=1, ls="--")
    for i, (x, y) in enumerate(pos):
        ax.add_patch(plt.Circle((x, y), 0.17, fc=ACCENT2 if i < 3 else ACCENT, ec=INK, zorder=3))
    ax.text(cx, 0.1, "3. Граф сходства, слабые\nсвязи (пунктир) отбрасываются", ha="center")
    arrow(ax, (7.2, 2.2), (8.0, 2.2), lw=1.5)
    # шаг 4: сообщества
    gx, gy = 9.4, 2.4
    ax.add_patch(plt.Circle((gx, gy), 0.85, fc="#f6e3dd", ec=ACCENT2, lw=1.5, ls="--"))
    for dx, dy in ((-0.35, 0.25), (0.35, 0.25), (0, -0.35)):
        ax.add_patch(plt.Circle((gx + dx, gy + dy), 0.17, fc=ACCENT2, ec=INK, zorder=3))
    for dx in (-0.5, 0.5):
        ax.add_patch(plt.Circle((gx + dx, 0.95), 0.17, fc=ACCENT, ec=INK, zorder=3))
    ax.text(gx, 0.1, "4. Плотная группа (Louvain/Leiden)\n→ на проверку аналитику", ha="center")
    save(fig, "fig1_3_coordination.png")


# 1.4 Наборы данных: размер и доля ботов
def fig_datasets():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [3, 2]})
    names = ["Varol-2017", "TwiBot-20", "TwiBot-22"]
    sizes = [2_500, 230_000, 1_000_000]
    bars = a1.bar(names, sizes, color=[GREY, GREY, ACCENT], width=0.55)
    a1.set_yscale("log")
    a1.set_ylim(1_000, 3_000_000)
    a1.set_ylabel("число аккаунтов (лог. шкала)")
    a1.set_title("а) размер наборов данных", fontsize=12)
    for b, s in zip(bars, sizes):
        a1.text(b.get_x() + b.get_width() / 2, s * 1.25, f"≈{s:,}".replace(",", " "), ha="center", fontsize=11)
    parts = ["обучающая", "валидационная"]
    share = [7.8, 28.0]
    bars = a2.bar(parts, share, color=[ACCENT, ACCENT2], width=0.5)
    a2.set_ylim(0, 35)
    a2.set_ylabel("доля ботов, %")
    a2.set_title("б) доля ботов в частях TwiBot-22", fontsize=12)
    for b, s in zip(bars, share):
        a2.text(b.get_x() + b.get_width() / 2, s + 0.8, f"{s:.1f} %".replace(".", ","), ha="center", fontsize=11)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=3)
    save(fig, "fig1_4_datasets.png")


# 1.5 Общая схема предлагаемой системы
def fig_system():
    fig, ax = canvas(11, 4.4)
    ax.set_ylim(-0.3, 4.4)
    box(ax, 0.1, 1.7, 1.9, 1.0, "Данные\nThreads / Twitter\n(профили, посты)", fc=LIGHT, size=11)
    box(ax, 2.6, 2.7, 2.2, 0.95, "Признаки\nаккаунта", size=11)
    box(ax, 2.6, 0.75, 2.2, 0.95, "Граф совместной\nактивности", size=11)
    box(ax, 5.4, 2.7, 2.2, 0.95, "Классификатор\n→ оценка и вклад\nпризнаков", size=11)
    box(ax, 5.4, 0.75, 2.2, 0.95, "Поиск сообществ\n→ группы", size=11)
    box(ax, 8.2, 1.7, 2.6, 1.0, "Очередь проверки:\nприоритетная / обычная /\nнедостаточно данных", fc="#f6e3dd", size=11)
    box(ax, 8.2, -0.15, 2.6, 0.9, "Аналитик\nставит метку", size=11)
    arrow(ax, (2.0, 2.4), (2.6, 3.1))
    arrow(ax, (2.0, 2.0), (2.6, 1.3))
    arrow(ax, (4.8, 3.17), (5.4, 3.17))
    arrow(ax, (4.8, 1.22), (5.4, 1.22))
    arrow(ax, (7.6, 3.1), (8.2, 2.45))
    arrow(ax, (7.6, 1.3), (8.2, 1.95))
    arrow(ax, (9.5, 1.7), (9.5, 0.77))
    ax.text(3.7, 3.85, "автоматизация", ha="center", color=ACCENT, fontsize=11)
    ax.text(3.7, 0.45, "координация", ha="center", color=ACCENT2, fontsize=11)
    save(fig, "fig1_5_system.png")


if __name__ == "__main__":
    fig_axes()
    fig_taxonomy()
    fig_coordination()
    fig_datasets()
    fig_system()
    print("saved to", OUT)
