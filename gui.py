"""
Top-level entry point and GUI layer for the **Explainable Hierarchy-Constrained
Multimodal Agent**, a platform for mechanistic analysis of Co-SAM buried
interfaces in perovskite photovoltaics.

Wraps the numerical pipeline (MolCalc, ML/DL training, SHAP analysis, LLM
reasoning) in a PySide6 application.
"""

from __future__ import annotations

import io
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from multiprocessing import Event, Pool, Process, Queue
from typing import TYPE_CHECKING, Optional, Union
import ctypes
import numpy as np
import pandas as pd
import psutil
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QFile,
    QIODevice,
    QObject,
    QPoint,
    QPointF,
    QRectF,
    Property,
    QPropertyAnimation,
    QSize,
    QThread,
    QTimer,
    QUrl,
    QVariantAnimation,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QKeySequence,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
    QShortcut,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextOption,
)
if TYPE_CHECKING:
    from acin_spectrum import ACINSpectrumBar

from PySide6.QtUiTools import QUiLoader
from agent_guide import GuideDialog, GuideMixin

try:
    import res_rcc  # noqa: F401
except Exception:
    res_rcc = None

from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSizePolicy,
    QSpacerItem,
    QSpinBox,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QStyle,
    QStyleOptionSlider,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

try:
    from BlurWindow.blurWindow import GlobalBlur
except Exception:
    GlobalBlur = None

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# ANSI -> HTML
# ---------------------------------------------------------------------------
_ANSI_FOREGROUND: dict[int, str] = {
    30: "#000000", 31: "#e06c75", 32: "#98c379", 33: "#e5c07b",
    34: "#61afef", 35: "#c678dd", 36: "#56b6c2", 37: "#abb2bf",
    39: "#dcdfe4", 90: "#5c6370", 91: "#f44747", 92: "#98c379",
    93: "#e5c07b", 94: "#61afef", 95: "#c678dd", 96: "#56b6c2",
    97: "#ffffff",
}

_ANSI_RE = re.compile(r"\x1b\[([\d;]*)m")


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def ansi_to_html(text: str, default_color: str = "#dcdfe4") -> str:
    html_parts: list[str] = []
    current_color = default_color
    last_pos = 0

    for match in _ANSI_RE.finditer(text):
        plain = text[last_pos:match.start()]
        if plain:
            html_parts.append(
                f'<span style="color:{current_color};">{_escape_html(plain)}</span>'
            )

        for code in (int(c) for c in match.group(1).split(";") if c.isdigit()):
            if code == 0:
                current_color = default_color
            elif code in _ANSI_FOREGROUND:
                current_color = _ANSI_FOREGROUND[code]

        last_pos = match.end()

    tail = text[last_pos:]
    if tail:
        html_parts.append(
            f'<span style="color:{current_color};">{_escape_html(tail)}</span>'
        )

    return (
        '<pre style="margin:0;padding:0;'
        "font-family: Consolas, 'Courier New', monospace;"
        'font-size:14px;line-height:0.8;white-space: pre-wrap;">'
        + "".join(html_parts)
        + "</pre>"
    )


# ---------------------------------------------------------------------------
# Markdown table repair
# ---------------------------------------------------------------------------
_LIST_ITEM_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+")

_INLINE_BULLET_RE = re.compile(
    r"(?<=[^\s])\s+-\s+(?="
    r"(?:[A-Z][A-Za-z0-9 _/()\-]{0,60}"
    r"|[\u4e00-\u9fff][\u4e00-\u9fffA-Za-z0-9 ]{0,30})"
    r"\s*:)"
)


def _split_inline_bullets(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        # Leave tables and headings untouched.
        if stripped.startswith("|") or stripped.startswith("#"):
            out.append(line)
            continue
        line = _INLINE_BULLET_RE.sub("\n- ", line)
        out.extend(line.split("\n"))
    return out


def _ensure_list_blank_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        m = _LIST_ITEM_RE.match(line)
        if m:
            indent = m.group(1)
            marker = m.group(2)
            is_unordered = marker in "-*+"

            if 0 < len(indent) < 4:
                line = "    " + line.lstrip()
                indent = "    "

            if out:
                prev = out[-1]
                if prev.strip() != "":
                    pm = _LIST_ITEM_RE.match(prev)
                    same_level_item = (
                        pm is not None
                        and len(pm.group(1)) == len(indent)
                        and (pm.group(2) in "-*+") == is_unordered
                    )
                    if not same_level_item:
                        out.append("")

            out.append(line)
            continue

        if out and line.strip() != "":
            prev = out[-1]
            if _LIST_ITEM_RE.match(prev) and not prev.startswith(("    ", "\t")):
                line = "    " + line

        out.append(line)
    return out


def _rebuild_table(block: list[str]) -> list[str]:
    sep_pattern = re.compile(r"^\|([\s\-:|]+|)+$")
    filtered = [ln for ln in block if not sep_pattern.fullmatch(ln.strip())]
    header_line = next((ln for ln in filtered if ln.strip().startswith("|")), None)
    if header_line is None:
        return block

    header_cells = [c.strip() for c in re.split(r"\|", header_line) if c.strip()]
    col_num = len(header_cells)
    if col_num <= 1:
        return block

    cells = [c.strip() for c in re.split(r"\|", " ".join(ln.strip() for ln in filtered))]
    cells = [c for c in cells if c != ""]
    out = [
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(["---"] * col_num) + " |",
    ]
    data = cells[col_num:]
    for i in range(0, len(data), col_num):
        row = data[i:i + col_num]
        row += [""] * (col_num - len(row))
        out.append("| " + " | ".join(row) + " |")
    return out


def fix_markdown_tables(md_text: str) -> str:
    """Repair LLM-generated Markdown tables."""
    out_lines: list[str] = []
    block: list[str] = []

    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            block.append(line)
            continue
        if block and stripped:
            block.append(line)          # wrapped continuation of the same table
            continue
        if block:
            out_lines.extend(_rebuild_table(block))
            block = []
        out_lines.append(line)

    if block:
        out_lines.extend(_rebuild_table(block))
    return "\n".join(out_lines)

def format_markdown_to_styled_html(md_text: str) -> str:
    """Convert Markdown to styled HTML with strict inline styles for QTextDocument."""
    import markdown

    # Python-Markdown needs 4 spaces for nested list items; LLM output often
    # uses 3, which collapses the sub-bullets into one long paragraph.
    md_text = re.sub(r"(?m)^ {1,3}- ", "    - ", md_text)
    content = fix_markdown_tables(md_text)
    html = markdown.markdown(
        content,
        extensions=["tables", "fenced_code", "sane_lists"],
    )

    html = re.sub(r'<p>', '<p style="color:#dcdfe4; margin-top:4px; margin-bottom:4px;">', html)
    html = re.sub(r'<li>', '<li style="color:#dcdfe4;">', html)
    html = re.sub(r'<td>', '<td style="color:#dcdfe4; border:1px solid #6a7383; padding:6px 10px;word-break:break-all;overflow-wrap:anywhere;">', html)
    html = re.sub(r'<th>',
                  '<th style="color:#ffffff; background-color:#2d3b55; border:1px solid #6a7383; padding:6px 10px;">',
                  html)
    html = re.sub(r'<strong>', '<strong style="color:#ffffff; font-weight:bold;">', html)
    html = re.sub(r'<table>', '<table style="border-collapse:collapse; margin:12px 0; width:100%;table-layout:fixed;">', html)
    html = re.sub(
        r"<code>",
        "<code style=\"background: transparent; padding: 0px 2px; "
        "color: #8ab4f8; font-family: Consolas, 'Courier New', monospace;\">",
        html,
    )

    return (
        "<html><body>"
        "<style>"
        "body { background-color: transparent; color: #dcdfe4; "
        "font-family: Consolas, 'Courier New', monospace; font-size: 13px; line-height: 1.6; }"
        "h1, h2, h3 { color: #e8eef8; border-bottom: 1px solid #3a4a68; padding-bottom: 6px; margin-top: 16px; }"
        "</style>"
        f"<div style='color:#dcdfe4;'>{html}</div>"
        "</body></html>"
    )



# ---------------------------------------------------------------------------
# Shared stylesheet fragments
# ---------------------------------------------------------------------------
DIALOG_BUTTON_QSS = """
QPushButton {
    background-color: rgba(168, 208, 255, 0.45);
    color: #ffffff;
    border: none;
    border-radius: 8px;
    font-family: 'Consolas';
    font-size: 13px;
}
QPushButton:hover  { background-color: #3b8bca; }
QPushButton:pressed { background-color: #1b6bAA; }
"""


def make_dialog_button(text: str, default: bool = False) -> QPushButton:
    btn = QPushButton(text)
    btn.setCursor(Qt.PointingHandCursor)
    btn.setMinimumWidth(85)
    btn.setMinimumHeight(32)
    btn.setStyleSheet(DIALOG_BUTTON_QSS)
    if default:
        btn.setDefault(True)
    return btn


# ---------------------------------------------------------------------------
# CPK Color & van der Waals Parameters
# ---------------------------------------------------------------------------
# Bondi vdW radii (Å). Marker area scaled proportional to atomic volume
# to retain relative atomic size visually.

CPK: dict[str, tuple[float, float, float]] = {
    "H":  (0.85, 0.90, 1.00),
    "C":  (0.28, 0.32, 0.42),
    "N":  (0.25, 0.65, 1.00),
    "O":  (1.00, 0.30, 0.45),
    "F":  (0.35, 1.00, 0.65),
    "Cl": (0.15, 0.95, 0.55),
    "Br": (0.95, 0.45, 0.25),
    "I":  (0.75, 0.35, 1.00),
    "S":  (1.00, 0.85, 0.20),
    "P":  (1.00, 0.55, 0.15),
}
VDW: dict[str, float] = {
    "H": 0.32, "C": 0.50, "N": 0.48, "O": 0.46, "F": 0.44,
    "Cl": 0.56, "Br": 0.62, "I": 0.70, "S": 0.58, "P": 0.58,
}



# ---------------------------------------------------------------------------
# 3D molecular geometry
# ---------------------------------------------------------------------------
def smiles_to_3d(smiles: str, seed: int = 42) -> tuple[Chem.Mol, np.ndarray]:
    """Embed SMILES into 3D with ETKDGv3 and relax with MMFF94."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True)

    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        # MMFF94 lacks parameters for some exotic atom types; geometry is
        # still usable as-is.
        pass

    return mol, mol.GetConformer().GetPositions()


def build_molecule(smiles: str, seed: int = 42):
    """Precompute per-atom render parameters for :class:'Molecule3DCanvas'."""
    mol, coords = smiles_to_3d(smiles, seed)
    coords = coords - coords.mean(axis=0)

    scale = max(float(np.abs(coords).max()), 2.0)

    colors, sizes = [], []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        colors.append(CPK.get(sym, (1.0, 0.0, 1.0)))
        r = VDW.get(sym, 0.45)
        sizes.append((r / scale * 55.0) ** 2)

    bonds = np.array(
        [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()],
        dtype=int,
    ).reshape(-1, 2)

    return coords, np.array(colors), np.array(sizes), bonds


def rotate(coords: np.ndarray, theta: float, axis: str = "y") -> np.ndarray:
    """Apply a right-handed rotation about a principal axis."""
    c, s = math.cos(theta), math.sin(theta)
    if axis == "y":
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == "x":
        R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    else:
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return coords @ R.T


# ---------------------------------------------------------------------------
# Animated 3D molecule canvas
# ---------------------------------------------------------------------------
class Molecule3DCanvas(FigureCanvasQTAgg):
    """Self-animating matplotlib canvas that renders one 3D molecule."""

    def __init__(
        self,
        smiles: str,
        n_frames: int = 180,
        fps: int = 30,
        tilt: float = 0.35,
        background: str = "none",
        title: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        self.figure = Figure(figsize=(5, 5), facecolor=background)
        super().__init__(self.figure)
        self.setParent(parent)

        self._coords, self._colors, self._sizes, self._bonds = build_molecule(smiles)
        self._coords = rotate(self._coords, tilt, "x")
        self._n_frames = n_frames
        self._fps = fps

        self._axes = self.figure.add_subplot(111, projection="3d")
        self._axes.set_facecolor(background)
        self._axes.set_axis_off()

        if title:
            self._axes.set_title(
                title,
                fontsize=4,
                fontweight="normal",
                fontfamily="Consolas",
                pad=12,
                color="#E8EAF0",
                path_effects=[
                    __import__("matplotlib.patheffects", fromlist=["withStroke"])
                    .withStroke(linewidth=1, foreground="#00000055", alpha=0.45)
                ],
            )

        self._scatter = self._axes.scatter(
            self._coords[:, 0], self._coords[:, 1], self._coords[:, 2],
            c=self._colors,
            s=self._sizes,
            edgecolors="white",
            linewidths=0.15,
            depthshade=False,
            alpha=0.95,
        )

        segments = np.stack(
            [self._coords[self._bonds[:, 0]], self._coords[self._bonds[:, 1]]],
            axis=1,
        )
        # Bonds thinner than the smallest atom marker => conventional
        # ball-and-stick look.
        avg_atom_pt = float(np.mean(np.sqrt(self._sizes)))
        self._bond_collection = Line3DCollection(
            segments, colors="#8a93a6",
            linewidths=min(1.0, avg_atom_pt / 5.0),
            alpha=0.65,
        )
        self._axes.add_collection3d(self._bond_collection)

        half = (self._coords.max(axis=0) - self._coords.min(axis=0)) / 2.0
        half = np.maximum(half, 2.0)
        self._axes.set_xlim(-half[0], half[0])
        self._axes.set_ylim(-half[1], half[1])
        self._axes.set_zlim(-half[2], half[2])
        self._axes.set_box_aspect(tuple(half))
        self._axes.view_init(elev=270, azim=180)

        self._animation = FuncAnimation(
            self.figure,
            self._update_frame,
            frames=self._n_frames,
            interval=1000 / self._fps,
            blit=False,
            cache_frame_data=False,
        )
        self.figure.subplots_adjust(left=0, right=1, top=1.05, bottom=-0.05)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

    def _update_frame(self, frame: int):
        theta = 2 * math.pi * frame / self._n_frames
        rotated = rotate(self._coords, theta, "x")
        self._scatter._offsets3d = (rotated[:, 0], rotated[:, 1], rotated[:, 2])
        self._bond_collection.set_segments(
            np.stack([rotated[self._bonds[:, 0]], rotated[self._bonds[:, 1]]], axis=1)
        )
        return self._scatter, self._bond_collection

    def stop_animation(self) -> None:
        try:
            anim = getattr(self, "_animation", None)
            if anim is not None:
                anim.event_source.stop()
                self._animation = None
        except Exception:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_animation()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Home-page bubbles
# ---------------------------------------------------------------------------
class BubbleParticle:

    def __init__(self, width: int, height: int) -> None:
        self.is_off_screen = False
        self.reset(width, height, initial=True)

    def reset(
        self,
        width: int,
        height: int,
        initial: bool = False,
        forced_x: Optional[float] = None,
        forced_y: Optional[float] = None,
    ) -> None:
        self.radius = random.uniform(50, 100)
        self.x = forced_x if forced_x is not None else random.uniform(self.radius, max(self.radius, width - self.radius))
        if forced_y is not None:
            self.y = forced_y
        elif initial:
            self.y = random.uniform(0, height)
        else:
            self.y = random.uniform(height, height + 200)

        self.speed = random.uniform(0.1, 0.5)
        self.alpha = random.randint(30, 120)
        self.start_alpha = self.alpha
        self.color = QColor(
            random.randint(150, 255),
            random.randint(150, 255),
            random.randint(200, 255),
        )
        self.wobble = random.uniform(0, 6.28)
        self.wobble_speed = random.uniform(0.05, 0.1)
        self.is_off_screen = False

    def update(self, width: int, height: int) -> None:
        self.y -= self.speed
        self.wobble += self.wobble_speed
        self.x += random.uniform(-0.3, 0.3)
        if self.y + self.radius < 0:
            self.is_off_screen = True


class BubbleBackgroundWidget(QWidget):

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setMouseTracking(False)

        self.bubbles: list[BubbleParticle] = [
            BubbleParticle(self.width(), self.height()) for _ in range(30)
        ]
        self.max_bubbles = 50

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_bubbles)
        self._timer.start(16)  # ~60 FPS

    def _idle_bubble(self) -> Optional[BubbleParticle]:
        for b in self.bubbles:
            if b.is_off_screen:
                return b
        return None

    def _update_bubbles(self) -> None:
        w, h = self.width(), self.height()
        for b in self.bubbles:
            b.update(w, h)
        if random.random() < 0.1:
            idle = self._idle_bubble()
            if idle:
                idle.reset(w, h)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        h_win = self.height()
        for b in self.bubbles:
            if b.is_off_screen:
                continue
            ratio = max(0.0, b.y / h_win)
            alpha = int(b.start_alpha * ratio * 1.1)

            gradient = QRadialGradient(b.x, b.y, b.radius)
            c = QColor(b.color)
            c.setAlpha(alpha)
            gradient.setColorAt(0.0, QColor(255, 255, 255, alpha // 4))
            gradient.setColorAt(0.4, c)
            gradient.setColorAt(1.0, QColor(c.red(), c.green(), c.blue(), 0))
            painter.setBrush(QBrush(gradient))
            painter.setPen(QPen(QColor(255, 255, 255, 0), 1))
            painter.drawEllipse(QPointF(b.x, b.y), b.radius, b.radius)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        idle = self._idle_bubble()
        if idle is not None:
            pos = event.position()
            idle.reset(self.width(), self.height(), forced_x=pos.x(), forced_y=pos.y())
            idle.speed = random.uniform(1.0, 3.0)
        super().mouseMoveEvent(event)


# ---------------------------------------------------------------------------
# Home-page magnifier
# ---------------------------------------------------------------------------
class MaskCanvas(QWidget):

    MAX_RADIUS = 35

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setMouseTracking(True)

        self._center = QPointF(0, 0)
        self._opacity = 0.0
        self._radius = 0.0

        self._opacity_anim = QPropertyAnimation(self, b"opacity")
        self._opacity_anim.setDuration(200)
        self._opacity_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self._radius_anim = QPropertyAnimation(self, b"radius")
        self._radius_anim.setDuration(200)
        self._radius_anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

    def _get_opacity(self) -> float:
        return self._opacity

    def _set_opacity(self, value: float) -> None:
        self._opacity = value
        self.update()

    opacity = Property(float, _get_opacity, _set_opacity)

    def _get_radius(self) -> float:
        return self._radius

    def _set_radius(self, value: float) -> None:
        self._radius = value
        self._center = self._clamp_center(self._center)
        self.update()

    radius = Property(float, _get_radius, _set_radius)

    def _clamp_center(self, pos: QPointF) -> QPointF:
        r = max(self._radius, 0.0)
        x = min(max(pos.x(), r), max(r, self.width() - r))
        y = min(max(pos.y(), r), max(r, self.height() - r))
        return QPointF(x, y)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)

        p.setFont(QFont("Consolas", 30))
        p.setPen(QColor("#00ffffff"))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Materialize the Unseen")

        if self._opacity < 0.001 or self._radius < 0.5:
            return

        p.setOpacity(self._opacity)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#a8d0ff"))
        p.drawEllipse(self._center, self._radius, self._radius)

        clip = QPainterPath()
        clip.addEllipse(self._center, self._radius, self._radius)
        p.setClipPath(clip)
        p.setPen(QColor("#1f3a5f"))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Materialize the Unseen")

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._center = self._clamp_center(event.position())
        self.update()
        super().mouseMoveEvent(event)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._opacity_anim.stop()
        self._opacity_anim.setEndValue(1.0)
        self._opacity_anim.start()
        self._radius_anim.stop()
        self._radius_anim.setEndValue(self.MAX_RADIUS)
        self._radius_anim.start()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._opacity_anim.stop()
        self._opacity_anim.setEndValue(0.0)
        self._opacity_anim.start()
        self._radius_anim.stop()
        self._radius_anim.setEndValue(0.0)
        self._radius_anim.start()

    def resizeEvent(self, event) -> None:  # noqa: N802
        if self._opacity < 0.001:
            self._center = QPointF(self.width() / 2, self.height() / 2)
        else:
            self._center = self._clamp_center(self._center)
        super().resizeEvent(event)


# ---------------------------------------------------------------------------
# Chat widgets
# ---------------------------------------------------------------------------
class MessageBubble(QFrame):
    """One chat bubble that renders Markdown incrementally."""

    heightChanged = Signal()

    def __init__(
        self,
        text: str = "",
        align: str = "left",
        kind: str = "ai",
        wrap: bool = True,
        contents_margins: tuple[int, int, int, int] = (12, 8, 12, 8),
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(kind)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(*contents_margins)

        self.label = QTextBrowser()
        self.label.setOpenExternalLinks(True)
        self.label.setFrameShape(QFrame.NoFrame)
        if align == "right":
            self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Minimum)
            self.label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Minimum)
            self.label.setMaximumWidth(720)
        else:
            self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
            self.label.setMinimumWidth(720)

        self.label.setStyleSheet(
            "QTextBrowser { background: transparent; border: none; color: #dcdfe4; "
            "font-family: Consolas, 'Courier New', monospace; font-size: 13px;}"
        )
        self.label.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.label.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.label.document().setDocumentMargin(0)
        layout.addWidget(self.label)

        self._bottom_layout = QHBoxLayout()
        self._bottom_layout.setContentsMargins(0, 4, 0, 0)
        self._bottom_layout.setSpacing(6)
        layout.addLayout(self._bottom_layout)

        self._align = align
        self._raw = text
        self._dirty = False

        self._render(text)

        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(60)
        self._flush_timer.timeout.connect(self._flush)

    def add_bottom_button(self, text: str, callback) -> None:
        """Attach an action button (e.g. *Save Report*) to the footer."""
        btn = QPushButton(text)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setIcon(QIcon(":/icons/save.svg"))
        btn.setIconSize(QSize(16, 16))
        btn.setStyleSheet(
            "QPushButton { background-color: transparent; color: #8b9bb4; "
            "border: none; border-radius: 6px; padding: 4px 10px; "
            "font-family: 'Consolas'; font-size: 12px; }"
            "QPushButton:hover { background-color: rgba(168, 208, 255, 0.1); "
            "color: #a8d0ff; }"
            "QPushButton:pressed { background-color: rgba(168, 208, 255, 0.2); }"
        )
        btn.clicked.connect(callback)
        self._bottom_layout.addSpacing(30)
        self._bottom_layout.addWidget(btn)
        self._bottom_layout.addStretch(1)

    def setText(self, text: str) -> None:  # noqa: N802
        self._raw = text
        self._dirty = False
        self._flush_timer.stop()
        self._render(text)

    def text(self) -> str:
        return self._raw

    def append(self, chunk: str) -> None:
        if not chunk:
            return
        self._raw += chunk
        self._dirty = True
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def finalize(self) -> None:
        if self._flush_timer.isActive():
            self._flush_timer.stop()
        self._flush()

    def setBubbleColor(self, bg_color: str, radius: int = 8) -> None:  # noqa: N802
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{"
            f" background-color: {bg_color};"
            f" border-radius: {radius}px;"
            f" }}"
        )

    def resizeEvent(self, event) -> None:  # noqa: N802
        parent_w = self.parentWidget().width() if self.parentWidget() else 800
        self.setMaximumWidth(int(parent_w * 1.0))
        super().resizeEvent(event)
        self._autosize()

    def _flush(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        self._render(self._raw)
        self.heightChanged.emit()

    def _render(self, md_text: str) -> None:
        import markdown

        if self._align == "right":
            html = (
                f'<div style="white-space:pre-wrap; color:#ffffff;">'
                f"{_escape_html(md_text)}</div>"
            )
        else:
            # Match the report page: 3-space nested bullets collapse otherwise.
            md_text = re.sub(r"(?m)^ {1,3}- ", "    - ", md_text)
            html = markdown.markdown(
                fix_markdown_tables(md_text),
                extensions=["tables", "fenced_code", "sane_lists"],
            )
            html = (
                    "<style>"
                    "body{font-family: Consolas, 'Courier New', monospace;}"
                    "table{"
                    "border-collapse:collapse;"
                    "margin:6px 0;"
                    "table-layout: fixed;"
                    "width:100%;"
                    "}"
                    "th,td{"
                    "border:1px solid #6a7383;"
                    "padding:4px 8px;"
                    "font-size:12px;"
                    "word-break:break-all;"
                    "overflow-wrap:anywhere;"
                    "}"
                    "th{background:#2d3b55;color:#fff;}"
                    "code{background:#2d3b55;padding:1px 4px;border-radius:3px;}"
                    "</style>" + html
            )
        self.label.setHtml(html)
        self._autosize()

    def _autosize(self) -> None:
        if self._align == "right":
            fm = self.label.fontMetrics()
            lines = self._raw.split("\n") or [""]
            text_w = max(fm.horizontalAdvance(line) for line in lines)
            wrap_w = min(text_w + 4, 480)
            self.label.setFixedWidth(max(wrap_w, 40))
        w = self.label.viewport().width()
        if w <= 0:
            return
        doc = self.label.document()
        doc.setTextWidth(w)
        h = int(doc.size().height()) + 4
        self.label.setMinimumHeight(h)
        self.label.setMaximumHeight(h)


class ThinkBox(QFrame):
    """Collapsible, streaming box that displays the LLM reasoning trace."""

    _SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    heightChanged = Signal()

    def __init__(
        self,
        title: str = " Reasoning process ",
        text: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("think")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 8, 12, 8)
        layout.setSpacing(0)

        self._title = title
        self._raw = text
        self._streaming = False

        self.header = QToolButton()
        self.header.setObjectName("thinkHeader")
        self.header.setCheckable(True)
        self.header.setChecked(False)
        self.header.setIcon(QIcon(":/icons/reasoning_process.svg"))
        self.header.setIconSize(QSize(20, 20))
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setStyleSheet(
            "QToolButton#thinkHeader { border: none; border-radius: 8px; "
            "background-color: rgba(30, 42, 68, 200); color: #FFFFFF; "
            "font-family: 'Consolas'; font-size: 14px; font-weight: bold; "
            "padding-left: 0px; padding-right: 12px; "
            "border-bottom: 1px solid rgba(168, 208, 255, 0.3); text-align: left; }"
            "QToolButton#thinkHeader:hover { color: #3478E8; }"
        )
        self.header.toggled.connect(self._toggle)
        layout.addWidget(self.header)

        self.body = QTextBrowser()
        self.body.setFrameShape(QFrame.NoFrame)
        self.body.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body.setStyleSheet(
            "QTextBrowser { font-family: 'Consolas', 'Courier New', monospace; font-size: 12px; "
            "color: #B0B6BF; background: transparent; border: none; }"
        )
        self.body.setObjectName("thinkBody")
        self.body.setVisible(False)
        layout.addWidget(self.body)

        self._spin_idx = 0
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(100)
        self._spin_timer.timeout.connect(self._tick_spinner)

        self._dirty = False
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(80)
        self._flush_timer.timeout.connect(self._flush)
        self._update_header_text()

    def text(self) -> str:
        return self._raw

    def append(self, chunk: str) -> None:
        if not chunk:
            return
        self._raw += chunk
        self._dirty = True
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def expand(self) -> None:
        if not self.header.isChecked():
            self.header.setChecked(True)

    def collapse(self) -> None:
        if self.header.isChecked():
            self.header.setChecked(False)

    def begin_stream(self, auto_expand: bool = True) -> None:
        self._streaming = True
        self._raw = ""
        self.body.setText("")
        self._spin_idx = 0
        if not self._spin_timer.isActive():
            self._spin_timer.start()
        self._update_header_text()
        if auto_expand:
            self.expand()

    def end_stream(self, auto_collapse: bool = True) -> None:
        self._streaming = False
        self._spin_timer.stop()
        self.finalize()
        self.body.adjustSize()
        self.updateGeometry()
        self._update_header_text()
        if auto_collapse:
            QTimer.singleShot(0, self.collapse)

    def finalize(self) -> None:
        if self._flush_timer.isActive():
            self._flush_timer.stop()
        self._flush()
        if self._streaming:
            self._streaming = False
            self._spin_timer.stop()
            self._update_header_text()

    def setText(self, text: str) -> None:  # noqa: N802
        self._raw = text
        self._dirty = False
        self._flush_timer.stop()
        self.body.setPlainText(text)
        self._autosize()
        if self._streaming:
            self._streaming = False
            self._spin_timer.stop()
            self._update_header_text()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._autosize()

    def _flush(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        self.body.setPlainText(self._raw)
        self._autosize()
        self.heightChanged.emit()

    def _update_header_text(self) -> None:
        if self._streaming:
            spin = self._SPINNER[self._spin_idx % len(self._SPINNER)]
            self.header.setText(f"{self._title} {spin}")
        else:
            arrow = "▼" if self.header.isChecked() else "▶︎"
            self.header.setText(f"{self._title} {arrow}")

    def _tick_spinner(self) -> None:
        if not self._streaming:
            self._spin_timer.stop()
            self._update_header_text()
            return
        self._spin_idx = (self._spin_idx + 1) % len(self._SPINNER)
        self._update_header_text()

    def _toggle(self, checked: bool) -> None:
        self.body.setVisible(checked)
        self._update_header_text()

    def _autosize(self) -> None:
        doc = self.body.document()
        doc.setTextWidth(self.body.viewport().width())
        self.body.setFixedHeight(int(doc.size().height()) + 4)


# ---------------------------------------------------------------------------
# Clickable thumbnail
# ---------------------------------------------------------------------------
class ClickablePixmapItem(QGraphicsPixmapItem):
    """'QGraphicsPixmapItem' that opens a full-res dialog on click."""

    def __init__(
        self,
        original: QPixmap,
        thumbnail: QPixmap,
        callback,
        parent: Optional[QGraphicsPixmapItem] = None,
    ) -> None:
        super().__init__(parent)
        self.original = original
        self.thumbnail = thumbnail
        self._callback = callback
        self.setPixmap(self.thumbnail)
        self.setAcceptHoverEvents(True)
        self.setTransformationMode(Qt.SmoothTransformation)
        self.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)

        self._shadow = QGraphicsDropShadowEffect()
        self._shadow.setBlurRadius(30)
        self._shadow.setColor(QColor(80, 160, 255, 180))
        self._shadow.setOffset(0, 0)
        self._shadow.setEnabled(False)
        self.setGraphicsEffect(self._shadow)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._callback is not None:
            self._callback(self)
        super().mousePressEvent(event)

    def hoverEnterEvent(self, event) -> None:  # noqa: N802
        self._shadow.setEnabled(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802
        self._shadow.setEnabled(False)
        super().hoverLeaveEvent(event)


# ---------------------------------------------------------------------------
# Molecule queue chips
# ---------------------------------------------------------------------------
class MolChip(QLabel):

    CHIP_WIDTH = 60
    CHIP_HEIGHT = 26

    def __init__(self, smiles: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.smiles = smiles
        self.setFixedSize(self.CHIP_WIDTH, self.CHIP_HEIGHT)
        self.setToolTip(smiles)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText(smiles if len(smiles) <= 14 else smiles[:13] + "…")
        self.apply_status("pending")

    @staticmethod
    def _rgba(hex_color: str, alpha: float) -> str:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    @staticmethod
    def _darken(hex_color: str, amount: int = 50) -> str:
        h = hex_color.lstrip("#")
        r = max(0, int(h[0:2], 16) - amount)
        g = max(0, int(h[2:4], 16) - amount)
        b = max(0, int(h[4:6], 16) - amount)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _style(self, status: str, thread_color: Optional[str] = None) -> str:
        radius = 9
        if status == "pending":
            bg, border, color, weight = (
                "rgba(140,150,170,0.22)",
                "rgba(180,190,210,0.38)",
                "#c8d0dc",
                "normal",
            )
        elif status == "orca":
            c = thread_color or "#61afef"
            cd = self._darken(c, 40)
            bg = (
                f"qlineargradient(x1:0, y1:0, x2:0, y2:1, "
                f"stop:0 {self._rgba(c, 0.95)}, stop:1 {self._rgba(cd, 0.95)})"
            )
            border, color, weight = self._rgba(c, 1.0), "#ffffff", "bold"
        elif status == "prop":
            c = thread_color or "#61afef"
            cd = self._darken(c, 40)
            bg = (
                f"qlineargradient(x1:0, y1:0, x2:0, y2:1, "
                f"stop:0 {self._rgba(c, 0.32)}, stop:1 {self._rgba(cd, 0.28)})"
            )
            border, color, weight = self._rgba(c, 0.50), "#e8eef8", "normal"
        elif status == "error":
            bg = (
                "qlineargradient(x1:0, y1:0, x2:0, y2:1, "
                "stop:0 rgba(224,108,117,0.95), stop:1 rgba(180,70,80,0.95))"
            )
            border, color, weight = "#e06c75", "#ffffff", "bold"
        else:
            bg, border, color, weight = (
                "rgba(140,150,170,0.22)",
                "rgba(180,190,210,0.38)",
                "#c8d0dc",
                "normal",
            )

        return (
            f"QLabel {{ background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: {radius}px; color: {color}; "
            f"font-family: 'Consolas'; font-size: 12px; "
            f"font-weight: {weight}; padding: 1px 6px; }}"
        )

    def apply_status(self, status: str, thread_color: Optional[str] = None) -> None:
        self.setStyleSheet(self._style(status, thread_color))


class MolQueueWidget(QWidget):

    _PALETTE = [
        "#61afef", "#98c379", "#e5c07b", "#c678dd",
        "#56b6c2", "#d19a66", "#ff9ecb", "#8a93a6",
    ]

    def __init__(self, smiles_list: list[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._chips: dict[str, MolChip] = {}
        self._status: dict[str, str] = {}
        self._thread_colors: dict[Union[int, str], str] = {}
        self._smile_thread: dict[str, Union[int, str]] = {}
        self._color_idx = 0
        self._animations: list[QPropertyAnimation] = []

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(6, 3, 6, 3)
        self._layout.setSpacing(6)
        self._layout.addStretch(1)

        for s in smiles_list:
            self._add_chip(s)

    def _add_chip(self, smiles: str) -> None:
        if smiles in self._chips:
            return
        chip = MolChip(smiles, self)
        self._layout.insertWidget(self._layout.count() - 1, chip)
        self._chips[smiles] = chip
        self._status[smiles] = "pending"

    def update_status(
        self, smiles: str, status: str, thread_id: Optional[Union[int, str]] = None
    ) -> None:
        if smiles not in self._chips:
            return

        if status == "orca":
            if thread_id is not None and thread_id not in self._thread_colors:
                self._thread_colors[thread_id] = self._PALETTE[
                    self._color_idx % len(self._PALETTE)
                ]
                self._color_idx += 1
            self._smile_thread[smiles] = thread_id
            color = self._thread_colors.get(thread_id)
            self._chips[smiles].apply_status("orca", color)
            self._status[smiles] = "orca"
            return

        if status == "prop":
            tid = self._smile_thread.get(smiles)
            color = self._thread_colors.get(tid) if tid is not None else None
            self._chips[smiles].apply_status("prop", color)
            self._status[smiles] = "prop"
            return

        if status == "error":
            self._chips[smiles].apply_status("error")
            self._status[smiles] = "error"
            return

        if status == "done":
            self._remove_chip(smiles)

    def _remove_chip(self, smiles: str) -> None:
        chip = self._chips.pop(smiles, None)
        if chip is None:
            return
        self._status.pop(smiles, None)
        self._smile_thread.pop(smiles, None)

        local_pos = chip.mapTo(self, QPoint(0, 0))
        w, h = chip.width(), chip.height()

        self._layout.removeWidget(chip)
        chip.setParent(self)
        chip.setGeometry(local_pos.x(), local_pos.y(), w, h)
        chip.raise_()
        chip.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        eff = QGraphicsOpacityEffect(chip)
        chip.setGraphicsEffect(eff)
        fade = QPropertyAnimation(eff, b"opacity", chip)
        fade.setDuration(200)
        fade.setStartValue(1.0)
        fade.setEndValue(0.0)
        fade.setEasingCurve(QEasingCurve.Type.OutCubic)

        rise = QPropertyAnimation(chip, b"pos", chip)
        rise.setDuration(200)
        rise.setStartValue(QPoint(local_pos.x(), local_pos.y()))
        rise.setEndValue(QPoint(local_pos.x(), local_pos.y() - 40))
        rise.setEasingCurve(QEasingCurve.Type.OutCubic)

        def _cleanup() -> None:
            try:
                chip.setParent(None)
                chip.deleteLater()
            except RuntimeError:
                pass
            self._animations = [a for a in self._animations if a is not fade and a is not rise]

        rise.finished.connect(_cleanup)
        self._animations.extend([fade, rise])
        fade.start()
        rise.start()


# ---------------------------------------------------------------------------
# Threading helpers
# ---------------------------------------------------------------------------
class WorkerThread(QThread):
    """Run a callable off the GUI thread and emit its result or error."""

    progress = Signal(int)
    results = Signal(object)
    log = Signal(str)
    error = Signal(str)

    def __init__(self, task, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._task = task
        self.error.connect(self._forward_error)

    def _forward_error(self, message: str) -> None:
        owner = getattr(MainWindow, "_active", None)
        if owner is not None:
            owner.status_signal.emit(message, "error")

    def run(self) -> None:
        try:
            self.results.emit(self._task())
        except Exception as exc:
            traceback.print_exc()
            self.error.emit(f"A background task failed: {exc}")
            self.log.emit(str(exc))


class QueueWriter:
    """File-like adapter that funnels child-process stdout into a queue."""

    def __init__(self, message_queue: "Queue") -> None:
        self._q = message_queue

    def write(self, s: str) -> None:
        if s and s.strip():
            self._q.put(s.rstrip("\n"))

    def flush(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class _UsageMeter(QProgressBar):
    def __init__(self, parent, title: str, auto_hide: bool = False, companion=None):
        super().__init__(parent)
        self._title = title
        self._auto_hide = auto_hide
        self.companion = companion
        self.setMinimum(0)
        self.setMaximum(100)
        self.setValue(0)
        self.setTextVisible(False)

    def setValue(self, value: int) -> None:  # noqa: N802
        last = getattr(self, "_last_value", 0)
        if self._auto_hide and 0 < value < last < 100:
            return  # keep the bar monotonic inside a task
        self._last_value = value
        super().setValue(value)
        if self._auto_hide:
            visible = value > 0
            self.setVisible(visible)
            if self.companion is not None:
                self.companion.setVisible(visible)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = rect.height() / 2.0
        painter.setPen(QPen(QColor(120, 150, 200, 90), 1))
        painter.setBrush(QColor(28, 34, 46, 200))
        painter.drawRoundedRect(rect, radius, radius)
        span = max(self.maximum() - self.minimum(), 1)
        ratio = (self.value() - self.minimum()) / span
        if ratio > 0:
            fill_width = rect.width() * ratio
            fill = QRectF(rect.left(), rect.top(), fill_width, rect.height())
            fill_radius = min(radius, fill_width / 2.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(74, 158, 255, 170))
            painter.drawRoundedRect(fill, fill_radius, fill_radius)
        painter.setPen(QColor("#dfe8f5"))
        font = painter.font()
        font.setPointSizeF(7.5)
        painter.setFont(font)
        percent = f"{int(round(ratio * 100))}%"
        text = f"{self._title} {percent}" if self._title else percent
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class _ExpandingScrollBar(QScrollBar):
    def __init__(self, orientation=Qt.Orientation.Vertical, parent=None):
        super().__init__(orientation, parent)
        self._vertical = orientation == Qt.Orientation.Vertical
        if self._vertical:
            self.setStyleSheet(
                "QScrollBar:vertical { background: transparent; border: none; width: 14px; }")
        else:
            self.setStyleSheet(
                "QScrollBar:horizontal { background: transparent; border: none; height: 14px; }")
        self._handle_width = 5.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_width)

    def _on_width(self, value) -> None:
        self._handle_width = float(value)
        self.update()

    def _animate_to(self, target: float) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._handle_width)
        self._anim.setEndValue(target)
        self._anim.start()

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self._animate_to(8.0)

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self._animate_to(5.0)

    def _handle_geometry(self):
        span = max(self.maximum() - self.minimum(), 1)
        visible = max(self.pageStep(), 1)
        if self._vertical:
            track = max(self.height(), 1)
        else:
            track = max(self.width(), 1)
        length = max(int(track * visible / (span + visible)), 24)
        length = min(length, track)
        ratio = (self.value() - self.minimum()) / span
        start = int((track - length) * ratio)
        return start, length

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        start, length = self._handle_geometry()
        pos = (event.position().y() if self._vertical
               else event.position().x())
        if start <= pos <= start + length:
            self._dragging = True
            self._grab_offset = pos - start
        else:
            page = self.pageStep()
            self.setValue(self.value() + (page if pos > start else -page))
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not getattr(self, "_dragging", False):
            super().mouseMoveEvent(event)
            return
        start, length = self._handle_geometry()
        track = self.height() if self._vertical else self.width()
        pos = (event.position().y() if self._vertical
               else event.position().x())
        usable = max(track - length, 1)
        ratio = min(max((pos - self._grab_offset) / usable, 0.0), 1.0)
        span = max(self.maximum() - self.minimum(), 1)
        self.setValue(int(self.minimum() + ratio * span))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._dragging = False
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        start, length = self._handle_geometry()
        if self._vertical:
            size = min(int(self._handle_width), max(self.width(), 4))
            x = self.width() - size
            rect = QRectF(x, start + 2, size, max(length - 4, 8))
            radius = size / 2.0
        else:
            size = min(int(self._handle_width), max(self.height(), 4))
            y = self.height() - size
            rect = QRectF(start + 2, y, max(length - 4, 8), size)
            radius = size / 2.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#3a4a68"))
        painter.drawRoundedRect(rect, radius, radius)


class _GripSplitterHandle(QSplitterHandle):

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self._glow = 60.0
        self._glow_anim = QVariantAnimation(self)
        self._glow_anim.setDuration(160)
        self._glow_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._glow_anim.valueChanged.connect(self._on_glow)

    def _on_glow(self, value) -> None:
        self._glow = float(value)
        self.update()

    def _animate_to(self, target: float) -> None:
        self._glow_anim.stop()
        self._glow_anim.setStartValue(self._glow)
        self._glow_anim.setEndValue(target)
        self._glow_anim.start()

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self._animate_to(165.0)

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self._animate_to(60.0)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, int(self._glow)))
        grow = (self._glow - 60.0) / 105.0 * 18.0
        if self.orientation() == Qt.Orientation.Horizontal:
            bar_w, bar_h = 3, 48 + grow
        else:
            bar_w, bar_h = 48 + grow, 3
        rect = QRectF((self.width() - bar_w) / 2,
                      (self.height() - bar_h) / 2, bar_w, bar_h)
        painter.drawRoundedRect(rect, 1.5, 1.5)


class GripSplitter(QSplitter):

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.setHandleWidth(9)

    def createHandle(self):
        return _GripSplitterHandle(self.orientation(), self)


class MainWindow(GuideMixin, QMainWindow):
    """Application window hosting every functional page."""

    status_signal = Signal(str, str)

    START_BUTTON_QSS = """
QPushButton {
    background-color: rgba(168, 208, 255, 0.45);
    border-radius: 15px;
    color: #ffffff;
    text-align: center;
}
QPushButton:hover   { background-color: #3b8bca; }
QPushButton:pressed { background-color: #1b6bAA; padding-top:8px;
                      padding-left:2px; padding-bottom:2px; }
QPushButton:disabled { background-color: rgba(66, 79, 104, 0.5); }
"""

    STOP_BUTTON_QSS = """
QPushButton {
    background-color: rgba(255, 190, 190, 0.45);
    border-radius: 15px;
    color: #ffffff;
    text-align: center;
}
QPushButton:hover   { background-color: #ca3b3b; }
QPushButton:pressed { background-color: #AA1b1b; padding-left:-2px;
                      padding-bottom:6px; }
QPushButton:disabled { background-color: rgba(66, 79, 104, 0.5); }
"""

    AGENT_SEND_BUTTON_QSS = """
QPushButton {
    background-color: rgba(168, 208, 255, 0.45);
    color: #ffffff;
    text-align: center;
    border-radius: 20px;
    padding-left: -3px;
}
QPushButton:hover   { background-color: #3b8bca; }
QPushButton:pressed { background-color: #1b6bAA; padding-top:8px;
                      padding-left:2px; padding-bottom:2px; }
QPushButton:disabled { background-color: rgba(66, 79, 104, 0.5); }
"""

    AGENT_STOP_BUTTON_QSS = """
QPushButton {
    background-color: rgba(255, 190, 190, 0.45);
    border-radius: 20px;
    padding-left: 0px;
}
QPushButton:hover   { background-color: #ca3b3b; }
QPushButton:pressed { background-color: #AA1b1b; padding-left:-2px;
                      padding-bottom:6px; }
QPushButton:disabled { background-color: rgba(66, 79, 104, 0.5); }
"""

    MENU_QSS = """
    QMenu { background-color: #1e2a44; color: #e8eef8; border: 1px solid #3a4a68;
            border-radius: 4px; font-family: 'Consolas'; font-size: 13px; }
    QMenu::item { padding: 6px 24px 6px 24px; }
    QMenu::item:selected { background-color: #3b8bca; color: #ffffff; }
    QMenu::item:disabled { color: #6b7280; }
    QMenu::separator { height: 1px; background: #3a4a68; margin: 4px 12px; }
    """

    DIALOG_QSS = """
    QDialog { background-color: #1e2a44; }
    QDialog QLabel { color: #e8eef8; font-family: 'Consolas'; font-size: 13px; }

    QTableWidget {
        background-color: #24304d; color: #e8eef8;
        gridline-color: #3a4a68; border: 1px solid #3a4a68;
        border-radius: 8px; outline: none; font-family: 'Consolas';
    }
    QTableWidget::item { padding: 2px 6px; }
    QTableWidget::item:selected { background: transparent; color: #e8eef8; }
    QHeaderView::section {
        background-color: #2d3b55; color: #ffffff;
        border: none; border-right: 1px solid #3a4a68;
        border-bottom: 1px solid #3a4a68;
        padding: 4px 8px; font-weight: bold; font-family: 'Consolas';
    }

    QComboBox {
        font: 12pt "Consolas";
        background-color: rgba(66, 79, 104, 1);
        border: 1px solid transparent;
        border-radius: 10px;
        font-size: 14px;
        color: rgb(255, 255, 255);
        padding-left: 8px; padding-right: 8px;
        min-height: 20px;
    }
    QComboBox:hover { background-color: rgb(74, 88, 115); border: 1px solid #3478e8; }
    QComboBox:focus { border: 1px solid #3478e8; }
    QComboBox:disabled { background-color: rgba(66, 79, 104, 0.35);
                         color: #6b7280;
                         border: 1px solid rgba(120, 130, 150, 0.2); }
    QComboBox::drop-down {
        subcontrol-origin: padding; subcontrol-position: center right;
        width: 28px; border: none;
        border-top-right-radius: 10px; border-bottom-right-radius: 10px;
        background: transparent;
    }
    QComboBox::drop-down:hover   { background-color: rgb(37, 52, 81); }
    QComboBox::drop-down:pressed { background-color: rgb(204, 204, 204); }
    QComboBox::down-arrow { image: url(:/icons/down_arrow.svg); width: 14px; height: 14px; }
    QComboBox::down-arrow:disabled { image: url(:/icons/down_arrow.svg); opacity: 0.4; }
    QComboBox QAbstractItemView {
        background-color: rgba(66, 79, 104, 1);
        color: rgb(255, 255, 255);
        border: 1px solid #3478e8;
        border-radius: 8px;
        selection-background-color: #3478e8;
        selection-color: #ffffff;
        outline: none; padding: 4px; font-family: 'Consolas';
    }
    QComboBox QAbstractItemView::item { min-height: 24px;
                                        padding-left: 8px; padding-right: 8px;
                                        border-radius: 6px; }
    QComboBox QAbstractItemView::item:hover { background-color: rgb(37, 52, 81); }
    QComboBox QAbstractItemView::item:selected {
        background-color: #3478e8; color: #ffffff;
    }

    QSpinBox, QDoubleSpinBox {
        font: 12pt "Consolas";
        background-color: rgba(66, 79, 104, 1);
        border: 0px solid #e2e4e8;
        border-radius: 10px;
        font-size: 14px;
        color: rgb(255, 255, 255);
        padding-right: 26px;
        min-height: 26px;
    }
    QSpinBox:hover, QDoubleSpinBox:hover { border: 1px solid #3478e8; }
    QSpinBox:focus, QDoubleSpinBox:focus { border: 1px solid #3478e8; }
    QSpinBox:disabled, QDoubleSpinBox:disabled {
        background-color: rgba(66, 79, 104, 0.35);
        color: #6b7280;
        border: 1px solid rgba(120, 130, 150, 0.2);
    }
    QSpinBox::up-button, QDoubleSpinBox::up-button {
        subcontrol-origin: border; subcontrol-position: top right;
        border-radius: 5px; width: 20px; height: 12px;
        margin: 2px 2px 0px 0px; background: transparent; border: none;
    }
    QSpinBox::down-button, QDoubleSpinBox::down-button {
        subcontrol-origin: border; subcontrol-position: bottom right;
        border-radius: 5px; width: 20px; height: 12px;
        margin: 0px 2px 2px 0px; background: transparent; border: none;
    }
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
        background-color: rgb(37, 52, 81);
    }
    QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
    QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {
        background-color: rgb(204, 204, 204);
    }
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
        image: url(:/icons/up_arrow.svg); width: 10px; height: 10px;
    }
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
        image: url(:/icons/down_arrow.svg); width: 10px; height: 10px;
    }

    QCheckBox { color: #ffffff; font-family: 'Consolas'; font-size: 14px; spacing: 8px; }
    QCheckBox::indicator {
        width: 18px; height: 18px;
        border: 1px solid rgb(120, 138, 172);
        border-radius: 5px;
        background-color: rgba(66, 79, 104, 1);
    }
    QCheckBox::indicator:hover   { border: 1px solid #3478e8;
                                   background-color: rgb(74, 88, 115); }
    QCheckBox::indicator:checked { border: 1px solid #3478e8;
                                   image: url(:/icons/check.svg); }
    QCheckBox::indicator:disabled { background-color: rgba(66, 79, 104, 0.35);
                                    border: 1px solid rgba(120, 130, 150, 0.3); }

    QPushButton {
        background-color: rgba(168, 208, 255, 0.45);
        color: #ffffff;
        border: none; border-radius: 8px;
        padding: 6px 18px; min-width: 70px;
        font-family: 'Consolas'; font-size: 13px;
    }
    QPushButton:hover   { background-color: #3b8bca; }
    QPushButton:pressed { background-color: #1b6bAA; }
    """

    MESSAGE_BOX_QSS = """
    QMessageBox { background-color: #1e2a44; }
    QMessageBox QLabel { color: #e8eef8; font-family: 'Consolas';
                         font-size: 13px; min-width: 260px; }
    QMessageBox QPushButton {
        background-color: rgba(168, 208, 255, 0.45);
        color: #ffffff; border: none; border-radius: 8px;
        padding: 6px 18px; min-width: 70px;
        font-family: 'Consolas'; font-size: 13px;
    }
    QMessageBox QPushButton:hover   { background-color: #3b8bca; }
    QMessageBox QPushButton:pressed { background-color: #1b6bAA; }
    """

    # Two-queue protocol between GUI and agent child process.
    MSG_PREFIX_THINK = "think"
    MSG_PREFIX_REPLY = "reply"
    MSG_PREFIX_INIT = "_init"
    MSG_PREFIX_END = "_end"
    MSG_PREFIX_ERROR = "_error_"
    MSG_PREFIX_PROGRESS = "_progr"

    TOOLTIP_QSS = (
        "QToolTip { background-color: #232936; color: #e6edf7;"
        " border: 1px solid rgba(120, 150, 200, 120); border-radius: 6px;"
        " padding: 6px 8px; font-size: 11px; }"
    )

    def __init__(self) -> None:
        super().__init__()

        MainWindow._active = self
        self.mol_calc_dir = os.path.join(self.get_base_dir(), "mol_calc")
        os.makedirs(self.mol_calc_dir, exist_ok=True)
        self.plots_dir = os.path.join(self.get_base_dir(), "plots")
        os.makedirs(self.plots_dir, exist_ok=True)
        self.temp_dir = os.path.join(self.get_base_dir(), "temp")
        os.makedirs(self.temp_dir, exist_ok=True)

        self._load_ui()
        self._autobind_widgets()

        self._init_state_widgets()
        self._init_main_ui()
        self._init_home()
        self._init_mol_calc()
        self._init_data()
        self._init_ml()
        self._init_dl()
        self._init_ranking()
        self._init_evaluation()
        self._init_agent()
        self._init_prediction()
        self._apply_tooltip_style()
    def _apply_tooltip_style(self) -> None:
        for widget in self.findChildren(QWidget):
            sheet = widget.styleSheet()
            if sheet and "QToolTip" not in sheet and "{" in sheet:
                widget.setStyleSheet(sheet + "\n" + self.TOOLTIP_QSS)

    # ------------------------------------------------------------------
    # UI loading
    # ------------------------------------------------------------------
    def _fade_in_page(self, index: int) -> None:
        page = self.stk_main.widget(index)
        if page is None:
            return
        effect = QGraphicsOpacityEffect(page)
        effect.setOpacity(0.0)
        page.setGraphicsEffect(effect)
        animation = QPropertyAnimation(effect, b"opacity", self)
        animation.setDuration(170)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.finished.connect(lambda: page.setGraphicsEffect(None))
        animation.finished.connect(animation.deleteLater)
        animation.start()

    def _autobind_widgets(self) -> None:
        seen = set()
        for widget in self.central_widget.findChildren(QWidget):
            name = widget.objectName()
            if not name or name in seen:
                continue
            seen.add(name)
            setattr(self, name, widget)
        from PySide6.QtWidgets import QLayout
        for layout in self.central_widget.findChildren(QLayout):
            name = layout.objectName()
            if name and not hasattr(self, name):
                setattr(self, name, layout)

    def _load_ui(self) -> None:
        if sys.platform == "win32":
            my_appid = f"nku.feel.ehcma-pvk.v1"
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(my_appid)
            except Exception:
                pass

        loader = QUiLoader()
        ui_path = os.path.join(self.get_base_dir(), "ehcma_main.ui")
        ui_file = QFile(ui_path)
        if not ui_file.open(QIODevice.ReadOnly):
            print(f"Cannot open UI file: {ui_path}")
            sys.exit(-1)
        self.central_widget = loader.load(ui_file)
        ui_file.close()

        if self.central_widget is None:
            print(f"ERROR: QUiLoader failed to load {ui_path}.")
            print("Check that the file exists, the XML is valid, and res_rcc is compiled.")
            sys.exit(-1)

        self.setWindowTitle("Explainable Hierarchy-Constrained Multimodal Agent")

        icon = QIcon(":/icons/window.png")
        self.setWindowIcon(icon)

        self.setCentralWidget(self.central_widget)

        self.central_widget.adjustSize()
        win_size = self.central_widget.size()

        if win_size.width() > 100 and win_size.height() > 100:
            self.setFixedSize(win_size)
        else:
            self.setFixedSize(1280, 800)

        self.setWindowFlags(self.windowFlags() & ~Qt.WindowMaximizeButtonHint)

        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.central_widget.setAttribute(Qt.WA_TranslucentBackground, True)

        self.central_widget.setStyleSheet(
            "background-color: rgba(40, 80, 160, 60);"
            "QAbstractScrollArea::corner { background: transparent; border: none; }"
        )

        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet((app.styleSheet() or "") + self.TOOLTIP_QSS)

        if GlobalBlur is not None:
            try:
                GlobalBlur(int(self.winId()), Dark=True, Acrylic=False, QWidget=self)
            except Exception:
                pass


    # ------------------------------------------------------------------
    # Status bar / state log
    # ------------------------------------------------------------------
    def _init_state_widgets(self) -> None:

        if self.txt_status_message is not None:
            self.txt_status_message.installEventFilter(self)
            viewport = self.txt_status_message.viewport()
            if viewport is not None:
                viewport.installEventFilter(self)
        self._notify("Ready.")

        if self.txt_state_log is not None:
            self.txt_state_log.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self._state_log_entries = []
        if self.cmb_state_filter is not None:
            self.cmb_state_filter.currentTextChanged.connect(
                lambda _text: self._render_state_log())

        self._previous_page = None
        self._last_logged_state = None
        self._last_logged_message = None
        self._status_error_active = False
        self._progress_token = 0
        self.status_signal.connect(self._notify)

        self.lbl_status_running = self._find_child_widget(
            QLabel, "lbl_status_running")
        self._running_anim = None
        if self.lbl_status_running is not None:
            effect = QGraphicsOpacityEffect(self.lbl_status_running)
            effect.setOpacity(1.0)
            self.lbl_status_running.setGraphicsEffect(effect)
            anim = QPropertyAnimation(effect, b"opacity", self)
            anim.setDuration(900)
            anim.setStartValue(1.0)
            anim.setKeyValueAt(0.5, 0.35)
            anim.setEndValue(1.0)
            anim.setLoopCount(-1)
            self._running_anim = anim

        self.btn_state_log_clear = self._find_child_widget(
            QPushButton, "btn_state_log_clear")
        if self.btn_state_log_clear is not None:
            self.btn_state_log_clear.clicked.connect(self.clear_state_log)

        if self.txt_status_message is not None:
            self.txt_status_message.setLineWrapMode(QPlainTextEdit.NoWrap)

        self.btn_bg_toggle = self._find_child_widget(
            QPushButton, "btn_bg_toggle")
        self._solid_background = False
        if self.btn_bg_toggle is not None:
            self.btn_bg_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_bg_toggle.clicked.connect(self.toggle_background)
        self._glass_central_sheet = self.central_widget.styleSheet()
        self._solid_central_sheet = re.sub(
            r"background-color:\s*[^;]+;",
            "background-color: #4a5872;",
            self._glass_central_sheet,
            count=1,
        )
        self.frame_main = self._find_child_widget(QFrame, "frame_main")
        self._glass_frame_sheet = (
            self.frame_main.styleSheet() if self.frame_main is not None else "")
        self._solid_frame_sheet = re.sub(
            r"background-color:\s*[^;]+;",
            "background-color: #3a475e;",
            self._glass_frame_sheet,
            count=1,
        )

        if self.btn_state_log_close is not None:
            self.btn_state_log_close.clicked.connect(self.close_state_log)

        self.pbar_main.setValue(0)

    # ------------------------------------------------------------------
    # Main chrome
    # ------------------------------------------------------------------
    def _init_main_ui(self) -> None:

        self.btn_open_runtime_dir.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.get_base_dir()))
        )

        self.btn_clear_cache.clicked.connect(self.clear_cache)

        self.stk_main.currentChanged.connect(self._fade_in_page)

        self.btn_nav_ml.clicked.connect(lambda: self.stk_main.setCurrentWidget(self.pg_ml))

        self.btn_nav_mol.clicked.connect(lambda: self.stk_main.setCurrentWidget(self.pg_mol))

        self.btn_nav_dl.clicked.connect(lambda: self.stk_main.setCurrentWidget(self.pg_dl))

        self.btn_nav_eval.clicked.connect(lambda: self.stk_main.setCurrentWidget(self.pg_eval))

        self.btn_nav_agent.clicked.connect(lambda: self.stk_main.setCurrentWidget(self.pg_agent))

        self.btn_nav_pred.clicked.connect(lambda: self.stk_main.setCurrentWidget(self.pg_pred))

        self.frm_navigation.setAttribute(Qt.WA_Hover, True)
        self.navigation_collapsed_width = self.frm_navigation.width()
        self.navigation_expanded_width = 171
        self.frm_navigation.setFixedWidth(self.navigation_collapsed_width)

        self.navigation_animation = QVariantAnimation(self)
        self.navigation_animation.setDuration(200)
        self.navigation_animation.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._navigation_buttons = self.frm_navigation.findChildren(QPushButton)
        self.navigation_animation.valueChanged.connect(
            lambda value: self._apply_navigation_width(int(value))
        )
        self._apply_navigation_width(self.navigation_collapsed_width)
        self.frm_navigation.installEventFilter(self)

        self.system_usage_timer = QTimer(self)
        self.system_usage_timer.timeout.connect(self.update_system_usage)
        self.system_usage_timer.start(2000)

        self.pbar_cpu.setValue(0)
        self.pbar_gpu.setValue(0)
        self._style_resource_bars()

    def _style_resource_bars(self) -> None:
        holder = self.pbar_cpu.parentWidget() if self.pbar_cpu is not None else None
        if holder is not None and self.pbar_cpu is not None:
            meter = _UsageMeter(holder, "CPU")
            meter.setGeometry(self.pbar_cpu.geometry())
            meter.setObjectName(self.pbar_cpu.objectName())
            self.pbar_cpu.hide()
            self.pbar_cpu = meter
        if holder is not None and self.pbar_gpu is not None:
            meter = _UsageMeter(holder, "GPU")
            meter.setGeometry(self.pbar_gpu.geometry())
            meter.setObjectName(self.pbar_gpu.objectName())
            self.pbar_gpu.hide()
            self.pbar_gpu = meter
        if holder is not None and self.pbar_main is not None:
            companion = self._find_child_widget(QLabel, "label_14")
            main = _UsageMeter(holder, "", auto_hide=True, companion=companion)
            main.setGeometry(self.pbar_main.geometry())
            main.setObjectName(self.pbar_main.objectName())
            main.setValue(self.pbar_main.value())
            self.pbar_main.hide()
            if companion is not None:
                companion.hide()
            self.pbar_main = main
            if getattr(self, "txt_status_message", None) is not None:
                self.txt_status_message.textChanged.connect(
                    lambda: self.pbar_main.setToolTip(
                        self.txt_status_message.toPlainText().strip()))

    def _install_grip(self, splitter_name: str, orientation,
                      sizes=None, stretch=None):
        splitter = self._find_child_widget(QSplitter, splitter_name)
        if splitter is None or splitter.parentWidget() is None:
            return None
        parent = splitter.parentWidget()
        grip = GripSplitter(orientation, parent)
        while splitter.count():
            child = splitter.widget(0)
            child.setParent(grip)
            grip.addWidget(child)
        layout = parent.layout()
        if layout is None:
            grip.deleteLater()
            return None
        layout.replaceWidget(splitter, grip)
        splitter.deleteLater()
        grip.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        if stretch:
            for index in stretch:
                layout.setStretch(index, 1)
        else:
            layout.setStretch(0, 0)
            layout.setStretch(1, 1)
        if sizes:
            grip.setSizes(sizes)
        return grip

    def _apply_navigation_width(self, width: int) -> None:
        self.frm_navigation.setFixedWidth(width)
        enabled = width >= self.navigation_expanded_width
        for btn in self._navigation_buttons:
            btn.setEnabled(enabled)

    # ------------------------------------------------------------------
    # Home page
    # ------------------------------------------------------------------
    def _init_home(self) -> None:
        self.bubble_widget = BubbleBackgroundWidget(self.pg_home)
        self.lay_home.addWidget(self.bubble_widget)

        self.btn_logo.clicked.connect(lambda: self.stk_main.setCurrentWidget(self.pg_home))

        placeholder = self._find_child_widget(QWidget, "wgt_mask_canvas")
        self.wgt_mask_canvas = MaskCanvas(placeholder.parentWidget())
        if placeholder.parentWidget().layout() is not None:
            placeholder.parentWidget().layout().replaceWidget(placeholder, self.wgt_mask_canvas)
        else:
            self.wgt_mask_canvas.setGeometry(placeholder.geometry())
            self.wgt_mask_canvas.show()
        placeholder.deleteLater()
        if self.btn_bg_toggle is not None:
            self.btn_bg_toggle.raise_()
            self.btn_bg_toggle.installEventFilter(self)
        if getattr(self, "btn_home_guide", None) is not None:
            self.btn_home_guide.clicked.connect(self.start_guide_from_home)
            card = self.frame_home_guide
            self._fit_home_card()
            QTimer.singleShot(300, self._fit_home_card)
            self.home_card_pos = card.pos()
            self._home_card_visible = False

            self.home_card_backdrop = QFrame(self.pg_home)
            self.home_card_backdrop.setGeometry(card.geometry())
            self.home_card_backdrop.setStyleSheet(
                "QFrame { background-color: rgba(0, 0, 0, 120);"
                " border-radius: 16px; }")
            shadow = QGraphicsDropShadowEffect(self.home_card_backdrop)
            shadow.setBlurRadius(26)
            shadow.setOffset(0, 7)
            shadow.setColor(QColor(0, 0, 0, 160))
            self.home_card_backdrop.setGraphicsEffect(shadow)
            self.home_card_backdrop.setVisible(False)

            self.home_card_effect = QGraphicsOpacityEffect(card)
            self.home_card_effect.setOpacity(1.0)
            card.setGraphicsEffect(self.home_card_effect)

            self.home_card_pos_anim = QPropertyAnimation(card, b"pos", self)
            self.home_card_pos_anim.setDuration(120)
            self.home_card_pos_anim.setEasingCurve(QEasingCurve.OutCubic)
            self.home_card_fade_anim = QPropertyAnimation(
                self.home_card_effect, b"opacity", self)
            self.home_card_fade_anim.setDuration(120)
            self.home_card_fade_anim.setStartValue(0.0)
            self.home_card_fade_anim.setEndValue(1.0)
            self.home_card_backdrop_anim = QPropertyAnimation(
                self.home_card_backdrop, b"pos", self)
            self.home_card_backdrop_anim.setDuration(120)
            self.home_card_backdrop_anim.setEasingCurve(QEasingCurve.OutCubic)

            card.raise_()
            card.setVisible(False)
            self.home_card_timer = QTimer(self)
            self.home_card_timer.setInterval(160)
            self.home_card_timer.timeout.connect(self._update_home_card)
            self.home_card_timer.start()

    def _fit_home_card(self) -> None:
        card = getattr(self, "frame_home_guide", None)
        if card is None or card.layout() is None:
            return
        card.setFixedWidth(212)
        card.layout().activate()
        body = getattr(self, "lbl_home_guide_text", None)
        if body is not None:
            metrics = body.fontMetrics()
            rect = metrics.boundingRect(0, 0, 174, 10000,
                                        Qt.TextWordWrap, body.text())
            body.setMinimumHeight(rect.height() + 2)
        hint = card.layout().sizeHint().height()
        hfw = card.layout().heightForWidth(212)
        needed = max(268, hint, hfw if hfw and hfw > 0 else 0)
        if abs(card.height() - needed) > 2:
            card.resize(212, needed)
        accent = getattr(self, "line_home_guide_accent", None)
        if accent is not None:
            accent.setFixedHeight(max(120, card.height() - 24))
        self.home_card_pos = card.pos()

    def _update_home_card(self) -> None:
        card = getattr(self, "frame_home_guide", None)
        if card is None:
            return
        if self.stk_main.currentWidget() is not self.pg_home:
            card.setVisible(False)
            return
        pos = self.pg_home.mapFromGlobal(QCursor.pos())
        zone = self.pg_home.rect()
        inside = zone.contains(pos) and pos.x() <= 232
        if not inside:
            inside = card.geometry().adjusted(-6, -6, 6, 6).contains(pos)
        if inside and not getattr(self, "_home_card_fitted", False):
            self._fit_home_card()
            self._home_card_fitted = True
        if inside == getattr(self, "_home_card_visible", False):
            return
        self._home_card_visible = inside
        if not inside:
            card.setVisible(False)
            self.home_card_backdrop.setVisible(False)
            return
        target = self.home_card_pos
        start = target - QPoint(12, 0)
        card.move(start)
        card.setVisible(True)
        card.raise_()
        self.home_card_backdrop.setGeometry(target.x(), target.y(),
                                            card.width(), card.height())
        self.home_card_backdrop.move(start)
        self.home_card_backdrop.setVisible(True)
        self.home_card_pos_anim.stop()
        self.home_card_pos_anim.setStartValue(start)
        self.home_card_pos_anim.setEndValue(target)
        self.home_card_pos_anim.start()
        self.home_card_backdrop_anim.stop()
        self.home_card_backdrop_anim.setStartValue(start)
        self.home_card_backdrop_anim.setEndValue(target)
        self.home_card_backdrop_anim.start()
        self.home_card_fade_anim.stop()
        self.home_card_fade_anim.start()

    # ------------------------------------------------------------------
    # Molecular calculation
    # ------------------------------------------------------------------
    def _init_mol_calc(self) -> None:
        self.mol_calc_settings_target_position = self.frm_mol_settings.pos()
        self.mol_calc_settings_hidden_position = QPoint(
            self.mol_calc_settings_target_position.x(),
            self.mol_calc_settings_target_position.y() + 500,
        )
        self.frm_mol_settings.move(self.mol_calc_settings_hidden_position)

        self.mol_calc_settings_shadow = QGraphicsDropShadowEffect(self.frm_mol_settings)
        self.mol_calc_settings_shadow.setBlurRadius(0)
        self.mol_calc_settings_shadow.setColor(QColor(80, 160, 255, 180))
        self.mol_calc_settings_shadow.setOffset(2, 2)
        self.frm_mol_settings.setGraphicsEffect(self.mol_calc_settings_shadow)

        self.mol_calc_settings_target_blur_radius = 10
        self.btn_mol_settings.clicked.connect(self.toggle_mol_calc_settings)
        self._is_mol_calc_settings_visible = False

        self.anim_mol_calc_settings_position = QPropertyAnimation(self.frm_mol_settings, b"pos")
        self.anim_mol_calc_settings_position.setDuration(200)
        self.anim_mol_calc_settings_position.setEasingCurve(QEasingCurve.Type.OutBack)

        self._register_settings_panel(self.frm_mol_settings, self.btn_mol_settings,
                                      self.toggle_mol_calc_settings,
                                      "_is_mol_calc_settings_visible")

        self.btn_mol_library.clicked.connect(self.open_molecule_library)

        self.txt_mol_smiles.setPlaceholderText("One SMILES per line")
        self.txt_mol_smiles.installEventFilter(self)
        self.txt_mol_smiles.verticalScrollBar().rangeChanged.connect(
            lambda *_: self._place_mol_overlays())

        self.lbl_mol_counts.setText(
            "<span style='color:#98c379;'>Valid - 0</span> "
            " | "
            "<span style='color:#e06c75;'>Invalid - 0</span>"
        )

        self.valid_smiles_list: list[str] = []
        self.invalid_smiles_lines: list[tuple[int, str, str]] = []

        self.mol_validate_timer = QTimer(self)
        self.mol_validate_timer.setSingleShot(True)
        self.mol_validate_timer.setInterval(300)
        self.mol_validate_timer.timeout.connect(self.validate_mol_smiles)
        self.txt_mol_smiles.textChanged.connect(self.mol_validate_timer.start)

        self._find_child_widget(QPushButton, "btn_mol_clear").clicked.connect(
            self.txt_mol_smiles.clear
        )
        self._find_child_widget(QPushButton, "btn_mol_import").clicked.connect(
            self.import_mol_smiles_csv
        )
        self._find_child_widget(QPushButton, "btn_mol_export").clicked.connect(
            self.export_mol_smiles_csv
        )


        if self.tbl_mol_results is not None:
            self.tbl_mol_results.setVerticalScrollBar(
                _ExpandingScrollBar(Qt.Orientation.Vertical, self.tbl_mol_results))
            self.tbl_mol_results.setHorizontalScrollBar(
                _ExpandingScrollBar(Qt.Orientation.Horizontal, self.tbl_mol_results))
        self.is_mol_table_dirty = False
        self.is_mol_table_loading = False
        self.tbl_mol_results.setEditTriggers(
            QTableWidget.DoubleClicked | QTableWidget.EditKeyPressed
        )
        self.tbl_mol_results.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tbl_mol_results.customContextMenuRequested.connect(
            self.on_mol_table_context_menu
        )
        self.tbl_mol_results.itemChanged.connect(self.on_mol_table_item_changed)

        self.btn_mol_start.setStyleSheet(self.START_BUTTON_QSS)
        self.btn_mol_start.clicked.connect(self.start_mol_calc)

        self.btn_mol_stop.setStyleSheet(self.STOP_BUTTON_QSS)
        self.btn_mol_stop.setEnabled(False)
        self.btn_mol_stop.clicked.connect(self.stop_mol_calc)

        self.mol_calc_process = None
        self.mol_calc_output_dir = self.get_base_dir()
        self.last_mol_calc_row_count = 0
        self.mol_calc_message_queue: Queue = Queue()
        self.mol_queue_widget = None
        self.mol_calc_timer = QTimer(self)
        self.mol_calc_timer.timeout.connect(self.on_mol_calc_tick)
        self.mol_calc_queue_timer = QTimer(self)
        self.mol_calc_queue_timer.timeout.connect(self.on_mol_calc_queue_tick)
        self.mol_page_body = self.central_widget.findChild(QWidget, "wdg_mol_body")
        self.mol_page = self.mol_page_body.parentWidget() if self.mol_page_body else None
        if self.mol_page_body is not None:
            page = self.mol_page_body.parentWidget()
            if page is not None:
                self.mol_page_body.setGeometry(page.rect())
                page.installEventFilter(self)
        if self.mol_page_body is not None and self.mol_page_body.layout() is not None:
            body_layout = self.mol_page_body.layout()
            if body_layout.count() >= 3:
                body_layout.setStretch(0, 1)
                body_layout.setStretch(1, 0)
                body_layout.setStretch(2, 0)
        QTimer.singleShot(0, self._place_mol_overlays)
        QTimer.singleShot(120, self._place_mol_overlays)
        self.stk_main.currentChanged.connect(self._on_main_page_changed)

    def _on_main_page_changed(self, index: int) -> None:
        page = self.stk_main.widget(index)
        self._update_agent_busy()
        bubble = getattr(self, "bubble_widget", None)
        if bubble is not None:
            if page is getattr(self, "pg_home", None):
                bubble._timer.start(16)
            else:
                bubble._timer.stop()
        if page is getattr(self, "mol_page", None):
            self._place_mol_overlays()
        elif page is getattr(self, "agent_page", None):
            self._place_agent_overlays()

    def _place_mol_overlays(self) -> None:
        if getattr(self, "mol_page_body", None) is not None and getattr(self, "mol_page", None) is not None:
            self.mol_page_body.setGeometry(self.mol_page.rect())
        box = self.txt_mol_smiles
        host = self.btn_mol_library.parentWidget()
        if host is None:
            return
        margin = 40
        top = box.mapTo(host, QPoint(box.width() - margin, 8))
        bottom = box.mapTo(host, QPoint(box.width() - margin, box.height() - 40))
        self.btn_mol_library.move(top)
        self.btn_mol_settings.move(bottom)
        self.btn_mol_library.raise_()
        self.btn_mol_settings.raise_()
        self.btn_mol_library.raise_()
        self.btn_mol_settings.raise_()

    # ------------------------------------------------------------------
    # Data assembly
    # ------------------------------------------------------------------
    def _init_data(self) -> None:
        self.txt_data_exp_path.setPlaceholderText(
            "Please select the experiment dataset CSV file..."
        )
        self.txt_data_smiles_path.setPlaceholderText(
            "Please select the SMILES dataset CSV file..."
        )

        for name in ("txt_data_exp_path", "txt_data_smiles_path"):
            edit = self._find_child_widget(QPlainTextEdit, name)
            if edit is not None:
                edit.setFixedHeight(42)
        def _size_combos():
            for combo in (self.cmb_data_method, self.cmb_data_basis):
                combo.setMinimumWidth(190)
                combo.setFixedHeight(42)

        QTimer.singleShot(0, _size_combos)

        self.btn_data_browse_exp.clicked.connect(self.browse_experiment_file)
        self.btn_data_browse_smiles.clicked.connect(self.browse_smiles_file)

        self.btn_data_merge.clicked.connect(self.merge_datasets)

        if self.tbl_data_preview is not None:
            self.tbl_data_preview.setVerticalScrollBar(
                _ExpandingScrollBar(Qt.Orientation.Vertical, self.tbl_data_preview))
            self.tbl_data_preview.setHorizontalScrollBar(
                _ExpandingScrollBar(Qt.Orientation.Horizontal, self.tbl_data_preview))
        if self.tbl_data_preview is not None:
            self.tbl_data_preview.setWordWrap(False)
            vheader = self.tbl_data_preview.verticalHeader()
            vheader.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
            vheader.setDefaultSectionSize(24)
        grip = self._install_grip("spl_data", Qt.Orientation.Vertical, [194, 370])
        if grip is not None:
            self.spl_data = grip
            grip.widget(0).setMinimumHeight(120)
            grip.widget(1).setMinimumHeight(160)
            grip.setOpaqueResize(True)

        self.lbl_data_counts.setText(
            "<span style='color:#8b9bb4;'>Select experiment and SMILES datasets...</span>"
        )

        self.data_counts_timer = QTimer(self)
        self.data_counts_timer.setSingleShot(True)
        self.data_counts_timer.setInterval(220)
        self.data_counts_timer.timeout.connect(self.refresh_data_counts)

        self.txt_data_exp_path.textChanged.connect(self.data_counts_timer.start)
        self.txt_data_smiles_path.textChanged.connect(self.data_counts_timer.start)
        self.cmb_data_method.currentTextChanged.connect(lambda _: self.data_counts_timer.start())
        self.cmb_data_basis.currentTextChanged.connect(lambda _: self.data_counts_timer.start())

        self.btn_nav_data.clicked.connect(
            lambda: (self.stk_main.setCurrentWidget(self.pg_data),
                     self.data_counts_timer.start())
        )

        QTimer.singleShot(300, self.refresh_data_counts)

    # ------------------------------------------------------------------
    # Machine-learning training
    # ------------------------------------------------------------------
    def _init_ml(self) -> None:
        """Wire the algorithm-selection list, hyperparameters, and logs."""
        self.ml_optimal_model: Optional[str] = None
        self.ml_optimal_model_file: Optional[str] = None
        self.ml_name_suffix: str = ""

        self.algorithm_list_widget = self._find_child_widget(QListWidget, "lst_ml_algorithms")
        self.algorithm_list_widget.itemChanged.connect(self.on_algorithm_check_changed)




        self.ml_performance_df = pd.DataFrame(columns=["name", "R2", "MSE", "MAE"])

        # Kept as a dict rather than inferred from widget text, so display
        # names can be localized without touching the worker contract.
        self.algorithm_display_names = {
            "LR": "LinearRegression",
            "Ridge": "RidgeRegression",
            "SVR": "SupportVectorRegression",
            "KNN": "KNeighborsRegressor",
            "DT": "DecisionTreeRegressor",
            "RF": "RandomForestRegressor",
            "ET": "ExtraTreesRegressor",
            "GBDT": "GradientBoostingRegressor",
            "AdaBoost": "AdaBoostRegressor",
            "XGBoost": "XGBRegressor",
            "LGBM": "LGBMRegressor",
            "CatBoost": "CatBoostRegressor",
        }

        self.btn_ml_start.clicked.connect(self.start_ml_training)

        self.ml_process = None
        self.selected_algorithm_count = 0
        self.ml_message_queue: Queue = Queue()
        self.ml_timer = QTimer(self)
        self.ml_timer.timeout.connect(self.on_ml_queue_tick)

        self.btn_ml_stop.setEnabled(False)
        self.btn_ml_stop.clicked.connect(self.stop_ml_training)
        self._adapt_ml_page()

    def _adapt_ml_page(self) -> None:
        def find(kind, name):
            return self._find_child_widget(kind, name)

        self._install_grip("spl_ml", Qt.Orientation.Vertical, [272, 310])

        for frame_name in ("frame_3", "frame_2"):
            frame = find(QFrame, frame_name)
            grid = frame.layout() if frame is not None else None
            if grid is None:
                continue
            grid.setColumnStretch(1, 2 if frame_name == "frame_2" else 1)
            if grid.columnCount() >= 8:
                for column in (3, 5, 7):
                    grid.setColumnStretch(column, 1)

        def _tune_labels():
            for name in ("label_9", "label_10", "label_46", "label_16",
                         "label_51", "label_11", "label_12"):
                label = find(QLabel, name)
                label.setMinimumWidth(label.sizeHint().width())

        QTimer.singleShot(0, _tune_labels)
        QTimer.singleShot(200, _tune_labels)

    # ------------------------------------------------------------------
    # Deep-learning training
    # ------------------------------------------------------------------
    def _init_dl(self) -> None:

        self.dl_performance_df = pd.DataFrame(columns=["R2", "MSE", "MAE", "Loss"])

        self.btn_dl_start.clicked.connect(self.start_dl_training)

        self.dl_process = None
        self.dl_message_queue: Queue = Queue()
        self.dl_timer = QTimer(self)
        self.dl_timer.timeout.connect(self.on_dl_queue_tick)

        self.btn_dl_stop.setEnabled(False)
        self.btn_dl_stop.clicked.connect(self.stop_dl_training)
        self._adapt_dl_page()

    def _adapt_dl_page(self) -> None:
        def find(kind, name):
            return self._find_child_widget(kind, name)

        self._install_grip("spl_dl", Qt.Orientation.Vertical, [300, 285])

        for frame_name in ("frame_5", "frame_6"):
            frame = find(QFrame, frame_name)
            grid = frame.layout() if frame is not None else None
            if grid is None:
                continue
            grid.setColumnStretch(1, 1)
            if frame_name == "frame_6":
                for column in (3, 5, 7):
                    grid.setColumnStretch(column, 1)

        def _tune_labels():
            for name in ("label_18", "label_19", "label_20", "label_22",
                         "label_24", "label_21", "label_44", "label_62",
                         "label_26", "label_27", "label_28", "label_33"):
                label = find(QLabel, name)
                label.setMinimumWidth(label.sizeHint().width())

        QTimer.singleShot(0, _tune_labels)
        QTimer.singleShot(200, _tune_labels)

    # ------------------------------------------------------------------
    # Substructure ranking
    # ------------------------------------------------------------------
    def _init_ranking(self) -> None:
        self.btn_rank_goto.clicked.connect(
            lambda: self.stk_main.setCurrentWidget(self.pg_rank)
        )

        self.btn_rank_run.clicked.connect(self.start_ranking)
        self.btn_rank_run.setEnabled(True)
        self.btn_rank_run.setStyleSheet(self.START_BUTTON_QSS)
        self.rank_stop_event = Event()

        self.btn_rank_back.clicked.connect(
            lambda: self.stk_main.setCurrentWidget(self.pg_dl)
        )

        self.gvw_rank_substructures.setVisible(False)
        self.gvw_rank_substructures.setRenderHint(QPainter.Antialiasing)
        self.ranking_scene = QGraphicsScene()
        self.gvw_rank_substructures.setScene(self.ranking_scene)

        self.gvw_rank_spectrum.setRenderHint(QPainter.Antialiasing)
        self.spectrum_scene = QGraphicsScene()
        self.gvw_rank_spectrum.setScene(self.spectrum_scene)

        self.rank_placeholder = self._find_child_widget(
            QGraphicsView, "graphicsView_rank_2"
        )
        self._install_grip("spl_rank", Qt.Orientation.Vertical, [365, 211])

        self.acin_substructure_weights: Optional[pd.DataFrame] = None
        self.spectrum_frame: Optional[QFrame] = None
        self.spectrum_canvas: Optional[FigureCanvasQTAgg] = None
        self.spectrum_plotter: Optional[ACINSpectrumBar] = None
        self.spectrum_fig: Optional[Figure] = None

    # ------------------------------------------------------------------
    # SHAP evaluation
    # ------------------------------------------------------------------
    def _init_evaluation(self) -> None:
        self.cmb_eval_shap_model.setEditable(True)
        self.cmb_eval_shap_model.lineEdit().setReadOnly(True)
        self.cmb_eval_shap_model.lineEdit().setPlaceholderText("Please select a model...")
        self.cmb_eval_shap_model.setCurrentIndex(-1)
        self.cmb_eval_shap_model.lineEdit().setStyleSheet("QLineEdit {padding-left: 5px;}")
        self.cmb_eval_shap_model.lineEdit().setFocusPolicy(Qt.NoFocus)
        self.cmb_eval_shap_model.installEventFilter(self)

        self.chk_eval_gam.setChecked(True)
        self.chk_eval_linear.setChecked(False)

        self.btn_group_eval_fitting_type = QButtonGroup(self)
        self.btn_group_eval_fitting_type.setExclusive(True)
        self.btn_group_eval_fitting_type.addButton(self.chk_eval_gam)
        self.btn_group_eval_fitting_type.addButton(self.chk_eval_linear)

        self.spl_eval_plots.setSizes([478, 478])

        self.gvw_eval_beeswarm.setRenderHint(QPainter.Antialiasing)
        self.beeswarm_scene = QGraphicsScene()
        self.gvw_eval_beeswarm.setScene(self.beeswarm_scene)

        self.gvw_eval_dependency.setRenderHint(QPainter.Antialiasing)
        self.dependency_scene = QGraphicsScene()
        self.gvw_eval_dependency.setScene(self.dependency_scene)

        self.btn_eval_analyse.clicked.connect(self.start_analysis)
        self.btn_eval_analyse.setEnabled(True)
        self.btn_eval_analyse.setStyleSheet(self.START_BUTTON_QSS)
        self.analysis_stop_event = Event()
        self._adapt_eval_page()

    def _adapt_eval_page(self) -> None:
        grip = self._install_grip(
            "spl_eval_plots", Qt.Orientation.Horizontal, [478, 478], stretch=[1])
        self.spl_eval_plots = grip
        bar = self.central_widget.findChild(QWidget, "wdg_eval_bar")
        if bar is not None:
            bar.setSizePolicy(QSizePolicy.Policy.Expanding,
                              QSizePolicy.Policy.Fixed)

    # ------------------------------------------------------------------
    # Agent page
    # ------------------------------------------------------------------
    def _init_agent_busy(self) -> None:
        self.lbl_agent_busy.setVisible(False)
        effect = QGraphicsOpacityEffect(self.lbl_agent_busy)
        effect.setOpacity(1.0)
        self.lbl_agent_busy.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", self)
        anim.setDuration(1200)
        anim.setStartValue(1.0)
        anim.setKeyValueAt(0.5, 0.25)
        anim.setEndValue(1.0)
        anim.setLoopCount(-1)
        self._agent_busy_anim = anim

    def _update_agent_busy(self) -> None:
        label = getattr(self, "lbl_agent_busy", None)
        if label is None:
            return
        busy = bool(getattr(self, "is_agent_running", False)
                    or getattr(self, "_guide_active", False))
        label.setVisible(busy)
        anim = getattr(self, "_agent_busy_anim", None)
        if anim is not None:
            if busy and anim.state() != QPropertyAnimation.Running:
                anim.start()
            elif not busy:
                anim.stop()

    def _init_agent(self) -> None:
        self.has_completed_initial_analysis = False
        self._init_guide()
        self.agent_timer = QTimer(self)
        self.agent_timer.timeout.connect(self.on_agent_queue_tick)

        self._scroll_timer = QTimer(self)
        self._programmatic_scroll = False
        self._auto_scroll = True
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(10)
        self._scroll_timer.timeout.connect(self._do_scroll_to_bottom)

        self.agent_message_queue: Queue = Queue()
        self.agent_command_queue: Queue = Queue()
        self.agent_stop_event = Event()
        self.is_agent_running = False
        self._update_agent_busy()
        self.current_think_box: Optional[ThinkBox] = None
        self.current_reply_bubble: Optional[MessageBubble] = None
        self.agent_process = None
        self.is_agent_reply_finished = False

        self.txt_agent_api_key = self._bind_agent_text_field(
            "txt_agent_api_key", "AGENT_API_KEY", "Please enter Agent API Key"
        )
        self.txt_agent_base_url = self._bind_agent_text_field(
            "txt_agent_base_url", "AGENT_BASE_URL", "Enter Agent base URL"
        )
        self.txt_agent_model_name = self._bind_agent_text_field(
            "txt_agent_model_name", "AGENT_MODEL_NAME", "Enter model"
        )

        self.cmb_agent_shap_model.setEditable(True)
        self.cmb_agent_shap_model.lineEdit().setReadOnly(True)
        self.cmb_agent_shap_model.lineEdit().setPlaceholderText("Please select a model...")
        self.cmb_agent_shap_model.setCurrentIndex(-1)
        self.cmb_agent_shap_model.lineEdit().setStyleSheet("QLineEdit {padding-left: 5px;}")
        self.cmb_agent_shap_model.lineEdit().setFocusPolicy(Qt.NoFocus)
        self.cmb_agent_shap_model.installEventFilter(self)

        self.chk_agent_gam.setChecked(True)
        self.chk_agent_linear.setChecked(False)
        self.btn_group_agent_fitting_type = QButtonGroup(self)
        self.btn_group_agent_fitting_type.setExclusive(True)
        self.btn_group_agent_fitting_type.addButton(self.chk_agent_gam)
        self.btn_group_agent_fitting_type.addButton(self.chk_agent_linear)

        self.scl_agent_chat.setWidgetResizable(True)
        self.scl_agent_chat.setViewportMargins(0, 0, 120, 0)

        self.chat_container = QWidget()
        self.messages_layout = QVBoxLayout(self.chat_container)
        self.messages_layout.setSpacing(14)
        self.messages_layout.addStretch(1)
        self.scl_agent_chat.setWidget(self.chat_container)

        scroll_bar = self.scl_agent_chat.verticalScrollBar()
        scroll_bar.valueChanged.connect(self.on_chat_scrolled)
        scroll_bar.rangeChanged.connect(self.on_chat_scroll_range_changed)

        self.sticky_header_btn = QToolButton(self.scl_agent_chat.viewport())
        self.sticky_header_btn.setObjectName("stickyHeader")
        self.sticky_header_btn.setIcon(QIcon(":/icons/reasoning_process.svg"))
        self.sticky_header_btn.setIconSize(QSize(20, 20))
        self.sticky_header_btn.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.sticky_header_btn.setStyleSheet(
            "QToolButton#stickyHeader { border: none; border-radius: 8px; "
            "background-color: rgba(30, 42, 68, 200); color: #FFFFFF; "
            "font-family: 'Consolas'; font-size: 14px; font-weight: bold; "
            "padding-left: 0px; padding-right: 12px; "
            "border-bottom: 1px solid rgba(168, 208, 255, 0.3); text-align: left; }"
            "QToolButton#stickyHeader:hover { color: #3478E8; }"
        )
        self.sticky_header_btn.hide()
        self.sticky_header_btn.clicked.connect(self.on_sticky_header_clicked)

        self._sticky_timer = QTimer(self)
        self._sticky_timer.setSingleShot(True)
        self._sticky_timer.setInterval(16)
        self._sticky_timer.timeout.connect(self._update_sticky_header)

        self.txt_agent_input.setPlaceholderText(
            "Please complete the initial analysis first..."
        )
        self.txt_agent_input.setEnabled(False)
        self.txt_agent_input.installEventFilter(self)
        self._init_agent_busy()
        self.txt_agent_input.verticalScrollBar().rangeChanged.connect(
            lambda *_: self._place_agent_overlays())

        self.btn_agent_send.clicked.connect(self.send_agent_message)
        self.btn_agent_send.setEnabled(True)
        self.btn_agent_send.setIcon(QIcon(":/icons/send.svg"))
        self.btn_agent_send.setIconSize(QSize(28, 28))
        self.btn_agent_send.setStyleSheet(self.AGENT_SEND_BUTTON_QSS)

        self.btn_agent_new_chat.clicked.connect(self.clear_agent_chat)
        self.btn_agent_new_chat.setEnabled(True)

        self.agent_settings_target_position = self.frm_agent_settings.pos()
        self.agent_settings_hidden_position = QPoint(
            self.agent_settings_target_position.x(),
            self.agent_settings_target_position.y() + 500,
        )
        self.frm_agent_settings.move(self.agent_settings_hidden_position)

        self.agent_settings_shadow = QGraphicsDropShadowEffect(self.frm_agent_settings)
        self.agent_settings_shadow.setBlurRadius(0)
        self.agent_settings_shadow.setColor(QColor(80, 160, 255, 180))
        self.agent_settings_shadow.setOffset(2, 2)
        self.frm_agent_settings.setGraphicsEffect(self.agent_settings_shadow)

        self.agent_settings_target_blur_radius = 10
        self.btn_agent_settings.clicked.connect(self.toggle_agent_settings)
        self._is_agent_settings_visible = False

        self.anim_agent_settings_position = QPropertyAnimation(self.frm_agent_settings, b"pos")
        self.anim_agent_settings_position.setDuration(200)
        self.anim_agent_settings_position.setEasingCurve(QEasingCurve.Type.OutBack)

        self._register_settings_panel(self.frm_agent_settings, self.btn_agent_settings,
                                      self.toggle_agent_settings,
                                      "_is_agent_settings_visible")

        self.btn_agent_load_report.clicked.connect(self.load_agent_report)
        QShortcut(QKeySequence("Ctrl+R"), self).activated.connect(self.show_last_report)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self.open_report_file)
        self.btn_report_close.clicked.connect(self.close_report_page)

        for target in (self.txt_report_content, self.pg_report):
            if target is None:
                continue
            target.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            target.customContextMenuRequested.connect(self.show_report_context_menu)

        if self.txt_report_content is not None:
            self.txt_report_content.setVerticalScrollBar(
                _ExpandingScrollBar(Qt.Orientation.Vertical, self.txt_report_content))

        if self.btn_save_as is not None:
            self.btn_save_as.setCursor(Qt.PointingHandCursor)
            self.btn_save_as.clicked.connect(self.show_save_as_menu)

        self.agent_page_body = self.central_widget.findChild(QWidget, "wdg_agent_body")
        self.agent_page = self.agent_page_body.parentWidget() if self.agent_page_body else None
        if self.agent_page_body is not None:
            page = self.agent_page_body.parentWidget()
            if page is not None:
                self.agent_page_body.setGeometry(page.rect())
                page.installEventFilter(self)

        self.latest_report_text = ""
        self.current_report_md = ""
        QTimer.singleShot(0, self._place_agent_overlays)
        QTimer.singleShot(150, self._place_agent_overlays)

    def _place_agent_overlays(self) -> None:
        button = getattr(self, "btn_agent_load_report", None)
        box = getattr(self, "txt_agent_input", None)
        if button is None or box is None:
            return
        body = getattr(self, "agent_page_body", None)
        page = getattr(self, "agent_page", None)
        if body is not None and page is not None:
            body.setGeometry(page.rect())
        body = getattr(self, "agent_page_body", None)
        host = body if body is not None else button.parentWidget()
        if host is None:
            return
        if button.parentWidget() is not host:
            button.setParent(host)
        margin = 37
        anchor = box.mapTo(host, QPoint(box.width() - margin,
                                       box.height() - 38))
        button.move(anchor)
        button.setEnabled(True)
        button.raise_()
        check = getattr(self, "btn_agent_load_report", None)
        if check is not None:
            check.raise_()
        column = next(
            (lay for lay in self.central_widget.findChildren(QVBoxLayout)
             if lay.objectName() == "vl_agent_right"),
            None,
        )
        if column is not None:
            column.setAlignment(self.btn_agent_send,
                                Qt.AlignmentFlag.AlignHCenter)
            column.setAlignment(self.chk_agent_thinking,
                                Qt.AlignmentFlag.AlignHCenter)

    # ------------------------------------------------------------------
    # Prediction page
    # ------------------------------------------------------------------
    def _init_prediction(self) -> None:
        self.gvw_pred_waterfall.setRenderHints(
            QPainter.Antialiasing | QPainter.SmoothPixmapTransform
        )
        self.waterfall_scene = QGraphicsScene()
        self.gvw_pred_waterfall.setScene(self.waterfall_scene)

        self.txt_pred_sam_1.setPlaceholderText("Enter SMILES string for SAM 1...")
        self.txt_pred_sam_1.textChanged.connect(self.on_sam_smiles_changed)

        self.txt_pred_sam_2.setPlaceholderText("Enter SMILES string for SAM 2...")
        self.txt_pred_sam_2.textChanged.connect(self.on_sam_smiles_changed)

        if self.dsp_pred_ratio is not None:
            self.dsp_pred_ratio.setRange(0.0, 1.0)

        self.cmb_pred_shap_model.setEditable(True)
        self.cmb_pred_shap_model.lineEdit().setReadOnly(True)
        self.cmb_pred_shap_model.lineEdit().setPlaceholderText("Please select a model...")
        self.cmb_pred_shap_model.setCurrentIndex(-1)
        self.cmb_pred_shap_model.lineEdit().setStyleSheet("QLineEdit {padding-left: 5px;}")
        self.cmb_pred_shap_model.lineEdit().setFocusPolicy(Qt.NoFocus)
        self.cmb_pred_shap_model.installEventFilter(self)

        self.btn_pred_run.clicked.connect(self.start_prediction)
        self.btn_pred_run.setEnabled(True)
        self.btn_pred_run.setStyleSheet(self.START_BUTTON_QSS)
        self.prediction_stop_event = Event()

        self.lay_pred_mol_display.setContentsMargins(0, 0, 0, 0)
        self.lay_pred_mol_display.setSpacing(0)
        if self.vl_pred_right is not None:
            self.vl_pred_right.setStretch(0, 0)
            self.vl_pred_right.setStretch(1, 1)
            self.vl_pred_right.setStretch(2, 0)

        self.pred_mol_placeholder = QLabel(
            "Run a prediction to render the 3D structure")
        self.pred_mol_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pred_mol_placeholder.setMinimumHeight(240)
        self.pred_mol_placeholder.setStyleSheet(
            "QLabel { color: rgba(200, 212, 232, 150); font-size: 12px; }")
        self.lay_pred_mol_display.addWidget(self.pred_mol_placeholder)
        self.canvas_sam_1: Optional[Molecule3DCanvas] = None
        self.canvas_sam_2: Optional[Molecule3DCanvas] = None
        self._adapt_pred_page()

    def _adapt_pred_page(self) -> None:
        self._install_grip(
            "spl_pred", Qt.Orientation.Horizontal, [431, 531], stretch=[1])

    # ==================================================================
    # Settings panels
    # ==================================================================
    def _register_settings_panel(self, panel, button, toggle, flag_name: str) -> None:
        if panel is None or button is None:
            return
        panels = getattr(self, "_settings_panels", None)
        if panels is None:
            panels = []
            self._settings_panels = panels
            QApplication.instance().installEventFilter(self)
        button.setCheckable(True)
        button.setStyleSheet(
            button.styleSheet()
            + f"\nQPushButton#{button.objectName()}:checked "
              "{ background-color: #3478E8; color: #FFFFFF; }"
        )
        shortcut = QShortcut(QKeySequence("Escape"), self)
        shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        shortcut.activated.connect(
            lambda: toggle() if getattr(self, flag_name, False) else None
        )
        panels.append((panel, button, toggle, flag_name))

    def _toggle_setting_panel(
        self,
        position_animation: QPropertyAnimation,
        visibility_flag_name: str,
        target_position: QPoint,
        hidden_position: QPoint,
        target_blur_radius: int,
    ) -> None:
        if position_animation.state() == QPropertyAnimation.Running:
            return

        show = not getattr(self, visibility_flag_name)
        panel = position_animation.targetObject()
        effect = getattr(panel, "graphicsEffect", lambda: None)()

        if effect is not None:
            effect.setEnabled(False)

        curve = QEasingCurve(QEasingCurve.Type.OutBack)
        curve.setOvershoot(1.05)
        position_animation.setDuration(170)
        position_animation.setEasingCurve(curve)
        position_animation.setStartValue(hidden_position if show else target_position)
        position_animation.setEndValue(target_position if show else hidden_position)

        def _settle() -> None:
            if effect is not None:
                effect.setBlurRadius(target_blur_radius if show else 0)
                effect.setEnabled(show)

        try:
            position_animation.finished.disconnect()
        except (RuntimeError, TypeError):
            pass
        position_animation.finished.connect(_settle)

        setattr(self, visibility_flag_name, show)
        position_animation.start()

    def toggle_mol_calc_settings(self) -> None:
        self._toggle_setting_panel(
            self.anim_mol_calc_settings_position,
            "_is_mol_calc_settings_visible",
            self.mol_calc_settings_target_position,
            self.mol_calc_settings_hidden_position,
            self.mol_calc_settings_target_blur_radius,
        )
        self.btn_mol_settings.setChecked(self._is_mol_calc_settings_visible)

    def toggle_agent_settings(self) -> None:
        self._toggle_setting_panel(
            self.anim_agent_settings_position,
            "_is_agent_settings_visible",
            self.agent_settings_target_position,
            self.agent_settings_hidden_position,
            self.agent_settings_target_blur_radius,
        )
        self.btn_agent_settings.setChecked(self._is_agent_settings_visible)

    # ==================================================================
    # Chat transcript insertion
    # ==================================================================
    def _add_aligned_widget(self, widget: QWidget, align: str) -> None:
        row = QHBoxLayout()
        if align == "right":
            row.addStretch(1)
            row.addWidget(widget)
        else:
            row.addWidget(widget, 1)
            row.addStretch(0)
        self.messages_layout.insertLayout(self.messages_layout.count() - 1, row)

    def add_user_message(self, text: str) -> None:
        bubble = MessageBubble(
            text,
            align="right",
            kind="user",
            contents_margins=(12, 12, 6, 6),
        )
        bubble.setBubbleColor("#4268a8")
        self._add_aligned_widget(bubble, "right")
        self.scroll_to_bottom()

    def add_reply_message(self, text: str = "") -> MessageBubble:
        bubble = MessageBubble(
            text,
            align="left",
            kind="ai",
            wrap=False,
            contents_margins=(42, 8, 12, 8),
        )
        bubble.heightChanged.connect(self.on_chat_content_height_changed)
        self._add_aligned_widget(bubble, "left")
        self.scroll_to_bottom()
        return bubble

    def add_think_box(self, text: str = "") -> ThinkBox:
        box = ThinkBox(text=text)
        box.begin_stream(auto_expand=True)
        box.heightChanged.connect(self.on_chat_content_height_changed)
        self._add_aligned_widget(box, "left")
        self.scroll_to_bottom()
        return box

    # ==================================================================
    # Chat scrolling
    # ==================================================================
    def on_chat_scroll_range_changed(self, minimum: int, maximum: int) -> None:
        if getattr(self, "_auto_scroll", True):
            self._programmatic_scroll = True
            self.scl_agent_chat.verticalScrollBar().setValue(maximum)
            self._programmatic_scroll = False
        self._sticky_timer.start()

    def on_chat_scrolled(self, value: int) -> None:
        if getattr(self, "_programmatic_scroll", False):
            return
        scroll_bar = self.scl_agent_chat.verticalScrollBar()
        self._auto_scroll = (scroll_bar.maximum() - value) < 50
        self._sticky_timer.start()

    def scroll_to_bottom(self) -> None:
        self._auto_scroll = True
        if not self._scroll_timer.isActive():
            self._scroll_timer.start()

    def _do_scroll_to_bottom(self) -> None:
        if not getattr(self, "_auto_scroll", True):
            return
        scroll_bar = self.scl_agent_chat.verticalScrollBar()
        self._programmatic_scroll = True
        scroll_bar.setValue(scroll_bar.maximum())
        self._programmatic_scroll = False

    def on_chat_content_height_changed(self) -> None:
        self._sticky_timer.start()
        if getattr(self, "_auto_scroll", True):
            if not self._scroll_timer.isActive():
                self._scroll_timer.start()

    # ==================================================================
    # Sticky header
    # ==================================================================
    def _update_sticky_header(self) -> None:
        if not hasattr(self, "sticky_header_btn") or self.sticky_header_btn is None:
            return

        scroll_value = self.scl_agent_chat.verticalScrollBar().value()
        active_box: Optional[ThinkBox] = None

        for i in range(self.messages_layout.count()):
            item = self.messages_layout.itemAt(i)
            if item is None or item.layout() is None:
                continue
            sub_layout = item.layout()
            if sub_layout.count() == 0:
                continue
            widget = sub_layout.itemAt(0).widget()
            if not isinstance(widget, ThinkBox):
                continue
            if not (widget.isVisible() and widget.header.isChecked()):
                continue

            position = widget.mapTo(self.chat_container, QPoint(0, 0))
            top = position.y()
            height = widget.height()
            if top < scroll_value < (top + height):
                active_box = widget
                break

        if active_box is None:
            self.sticky_header_btn.hide()
            return

        self.sticky_header_btn.setText(active_box.header.text())
        self.sticky_header_btn.setIcon(active_box.header.icon())
        self.sticky_header_btn.show()
        self.sticky_header_btn.raise_()

        header_position = active_box.header.mapTo(
            self.scl_agent_chat.viewport(), QPoint(0, 0)
        )
        self.sticky_header_btn.setGeometry(
            header_position.x(),
            17,
            active_box.header.width(),
            active_box.header.height(),
        )
        self.sticky_header_btn._active_box = active_box

    def on_sticky_header_clicked(self) -> None:
        box = getattr(self.sticky_header_btn, "_active_box", None)
        if box is None:
            return

        position = box.mapTo(self.chat_container, QPoint(0, 0))
        box.collapse()
        self.scl_agent_chat.verticalScrollBar().setValue(position.y())
        self.sticky_header_btn.hide()

    # ==================================================================
    # Report sub-page
    # ==================================================================
    def show_save_as_menu(self) -> None:
        if self.btn_save_as is None:
            return

        menu = self._make_menu(self.btn_save_as)

        report_text = self.current_report_md
        if not report_text.strip():
            report_text = self.txt_report_content.toPlainText()

        action_md = menu.addAction("Save as Markdown (.md)")
        action_txt = menu.addAction("Save as Text (.txt)")
        menu.addSeparator()
        action_img = menu.addAction("Save as Image (.png)")

        action_md.triggered.connect(lambda: self.save_agent_report(report_text, forced_format="md"))
        action_txt.triggered.connect(lambda: self.save_agent_report(report_text, forced_format="txt"))
        action_img.triggered.connect(lambda: self.save_report_as_image(report_text))

        menu.exec(self.btn_save_as.mapToGlobal(QPoint(0, self.btn_save_as.height())))

    def save_agent_report(self, text_to_save: Optional[str] = None, forced_format: Optional[str] = None) -> None:
        if not isinstance(text_to_save, str):
            text_to_save = self.latest_report_text

        target_text = text_to_save if text_to_save.strip() else self.latest_report_text
        if not target_text.strip():
            self._notify("No report to save.", "warning")
            return

        file_filter = "Markdown Files (*.md);;Text Files (*.txt);;All Files (*)"
        default_name = "MSEC_Report.md"

        if forced_format == "md":
            file_filter = "Markdown Files (*.md)"
            default_name = "MSEC_Report.md"
        elif forced_format == "txt":
            file_filter = "Text Files (*.txt)"
            default_name = "MSEC_Report.txt"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Report",
            os.path.join(self.get_base_dir(), default_name),
            file_filter,
        )
        if not file_path:
            return

        if forced_format and not file_path.lower().endswith(f".{forced_format}"):
            file_path += f".{forced_format}"

        try:
            with open(file_path, "w", encoding="utf-8") as fh:
                fh.write(target_text)
            self._notify(f"Report saved to {file_path}")
        except Exception as exc:
            self._notify(f"Failed to save report: {exc}", "error")

    def load_agent_report(self) -> None:
        if self.current_report_md.strip():
            self.show_last_report()
            return
        self.open_report_file()

    def open_report_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Report",
            self.get_base_dir(),
            "Markdown Files (*.md);;Text Files (*.txt);;All Files (*)",
        )
        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8-sig") as fh:
                content = fh.read()

            self.current_report_md = content
            styled_html = format_markdown_to_styled_html(content)
            self.txt_report_content.setHtml(styled_html)

            self.stk_main.setCurrentWidget(self.pg_report)
            self._notify(f"Report loaded from {file_path}")
        except Exception as exc:
            self._notify(f"Failed to load report: {exc}", "error")

    def show_report_context_menu(self, pos) -> None:
        menu = self._make_menu(self.txt_report_content)
        open_action = menu.addAction("Open new report...")
        open_action.setShortcut(QKeySequence("Ctrl+O"))
        open_action.triggered.connect(self.open_report_file)

        last_action = menu.addAction("Show last report")
        last_action.setShortcut(QKeySequence("Ctrl+R"))
        last_action.triggered.connect(self.show_last_report)

        menu.addSeparator()
        save_md = menu.addAction("Save as Markdown...")
        save_md.triggered.connect(
            lambda: self.save_agent_report(self.current_report_md, forced_format="md"))
        save_img = menu.addAction("Save as image...")
        save_img.triggered.connect(
            lambda: self.save_report_as_image(self.current_report_md))

        menu.addSeparator()
        close_action = menu.addAction("Close report")
        close_action.triggered.connect(self.close_report_page)

        source = self.sender()
        global_pos = (source.mapToGlobal(pos) if hasattr(source, "mapToGlobal")
                      else self.txt_report_content.mapToGlobal(pos))
        menu.exec(global_pos)

    def show_last_report(self) -> None:
        if not self.current_report_md.strip():
            self._notify("No report loaded yet. Use Load Report or Ctrl+O.", "warning")
            return
        self.txt_report_content.setHtml(format_markdown_to_styled_html(self.current_report_md))
        self.stk_main.setCurrentWidget(self.pg_report)
        self._notify("Showing the last report. Ctrl+O opens another file.")

    def save_report_as_image(self, text_to_save: Optional[str] = None) -> None:
        if not isinstance(text_to_save, str):
            text_to_save = self.current_report_md
            if not text_to_save.strip():
                text_to_save = self.txt_report_content.toPlainText()

        if not text_to_save.strip():
            self._notify("No report content to save.", "warning")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Report as Image",
            os.path.join(self.get_base_dir(), "MSEC_Report.png"),
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)",
        )
        if not file_path:
            return

        if not file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            file_path += '.png'

        try:
            if text_to_save.strip() == self.txt_report_content.toPlainText().strip():
                doc = self.txt_report_content.document().clone()
            else:
                styled_html = format_markdown_to_styled_html(text_to_save)
                doc = QTextDocument()
                doc.setHtml(styled_html)

            current_width = self.txt_report_content.viewport().width()
            if current_width <= 0:
                current_width = 800
            doc.setTextWidth(current_width)

            padding = 20
            width = int(doc.size().width()) + padding * 2
            height = int(doc.size().height()) + padding * 2

            image = QImage(width, height, QImage.Format_ARGB32)
            image.fill(QColor("#1e2a44"))

            painter = QPainter(image)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setRenderHint(QPainter.TextAntialiasing)

            painter.translate(padding, padding)
            doc.drawContents(painter)
            painter.end()

            if image.save(file_path):
                self._notify(f"Report image saved to {file_path}")
            else:
                self._notify("Failed to save report image.", "error")

        except Exception as exc:
            self._notify(f"Failed to save image: {exc}", "error")

    def close_report_page(self) -> None:
        """Return to the agent page; the report stays cached for Ctrl+R."""
        self.stk_main.setCurrentWidget(self.pg_agent)
        self._notify("Report closed. Ctrl+R reopens it.")

    # ==================================================================
    # Agent lifecycle
    # ==================================================================
    def clear_agent_chat(self) -> None:
        self.btn_agent_send.setEnabled(False)
        self.agent_stop_event.set()

        if self.agent_process is not None:
            try:
                if self.agent_process.is_alive():
                    self.agent_process.join(timeout=1.0)
                    if self.agent_process.is_alive():
                        self.agent_process.terminate()
                        self.agent_process.join(timeout=1.0)
            except Exception:
                pass
            finally:
                self.agent_process = None
                self.txt_status_message.setPlainText("Ready.")

        self.agent_message_queue = Queue()
        self.agent_command_queue = Queue()

        if isinstance(self.current_think_box, ThinkBox):
            try:
                self.current_think_box.end_stream(auto_collapse=False)
            except Exception:
                pass
        self.current_think_box = None
        self.current_reply_bubble = None

        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            if item is None:
                break
            if item.layout() is not None:
                sub_layout = item.layout()
                while sub_layout.count():
                    sub_item = sub_layout.takeAt(0)
                    widget = sub_item.widget()
                    if widget is not None:
                        widget.setParent(None)
                        widget.deleteLater()
            elif item.widget() is not None:
                widget = item.widget()
                widget.setParent(None)
                widget.deleteLater()

        self.txt_agent_input.setPlaceholderText(
            "Please complete the initial analysis first..."
        )
        self.txt_agent_input.setEnabled(False)
        self.has_completed_initial_analysis = False
        self._init_guide()
        self.is_agent_running = False
        self.agent_timer.stop()
        self._update_agent_busy()

        self._set_task_idle(
            self.btn_agent_send,
            self.send_agent_message,
            idle_text=None,
            idle_qss=self.AGENT_SEND_BUTTON_QSS,
            icon=QIcon(":/icons/send.svg"),
            icon_size=QSize(28, 28),
        )

        self.agent_timer.stop()
        self.scroll_to_bottom()
        self.sticky_header_btn.hide()
        self.pbar_main.setValue(0)
        self.agent_stop_event.clear()

    def stop_agent(self) -> None:
        self.agent_stop_event.set()
        was_guide = bool(
            getattr(self, "_guide_active", False)
            or getattr(self, "_guide_pending", None)
            or getattr(self, "_guide_closing", False)
            or getattr(self, "_guide_summary_pending", False)
            or getattr(self, "_guide_end_pending", False))
        pending = getattr(self, "_guide_pending", None)
        kind = pending.get("kind") if pending else None
        stoppers = {"ml": self.stop_ml_training,
                    "dl": self.stop_dl_training,
                    "ranking": self.stop_ranking,
                    "shap": self.stop_analysis}
        if kind in stoppers:
            try:
                stoppers[kind]()
            except Exception:
                pass
        if kind in {"shap", "ranking"}:
            return
        if was_guide:
            if getattr(self, "_guide_active", False) or pending is not None:
                self._guide_abort("Agent stopped by the user.")
            return
        self.is_agent_running = False
        self._guide_user_cancelled = True
        pending = getattr(self, "_guide_pending", None)
        if pending is not None:
            self._guide_pending = None
            self._guide_reply({"id": pending["id"], "status": "cancelled"})
        self._guide_active = False
        self._guide_watchdog_stop()
        self._close_guide_think_box()
        self._update_agent_busy()

        if isinstance(self.current_think_box, ThinkBox):
            try:
                self.current_think_box.end_stream(auto_collapse=True)
            except Exception:
                pass
        self.current_think_box = None
        self.current_reply_bubble = None

        if self.agent_process is not None:
            try:
                if self.agent_process.is_alive():
                    self.agent_process.terminate()
                    self.agent_process.join(timeout=1.0)
            except Exception:
                pass
            self.agent_process = None

        self.agent_timer.stop()

        self._set_task_idle(
            self.btn_agent_send,
            self.send_agent_message,
            idle_text=None,
            idle_qss=self.AGENT_SEND_BUTTON_QSS,
            icon=QIcon(":/icons/send"),
            icon_size=QSize(28, 28),
        )

    def create_agent_process(
        self,
        command_queue: "Queue",
        message_queue: "Queue",
        stop_event: Event,
        api_key: str,
        base_url: str,
        llm_model: str,
        temperature: float,
        max_tokens: int,
        descriptor_top_n: int,
        thinking: bool,
        base_dir: str,
    ) -> None:
        if self.agent_process and self.agent_process.is_alive():
            return

        agent_process = Process(
            target=agent_worker,
            args=(
                command_queue,
                message_queue,
                stop_event,
                api_key,
                base_url,
                llm_model,
                temperature,
                max_tokens,
                descriptor_top_n,
                thinking,
                base_dir,
            ),
        )
        agent_process.start()
        self.agent_process = agent_process

    def _agent_init_payload(self):
        models_path = os.path.join(self.get_base_dir(), "ml_models")
        model = self.cmb_agent_shap_model.currentText().strip()
        if not model:
            models = [m["stem"] for m in _model_list(models_path)]
            if not models:
                self._notify("No trained ML model found. Run ML training first.",
                             "error")
                return None
            model = models[0]
            self.cmb_agent_shap_model.setCurrentText(model)
        if model.lower() == "optimal":
            model = self.ml_optimal_model_file or self.ml_optimal_model
        meta = _model_meta(models_path, model)
        train_size = float(meta["split"]) if meta else 0.8
        random_state = int(meta["seed"]) if meta else 42
        checked = self.btn_group_agent_fitting_type.checkedButton()
        fitting_model = (checked.text().lower() if checked is not None
                         else "gam")
        if self.acin_substructure_weights is None:
            self.load_acin_substructure_weights()
        return [
            "init",
            [
                models_path,
                train_size,
                random_state,
                model,
                fitting_model,
                self.spn_agent_substructure_top_k.value(),
                self.acin_substructure_weights,
                self.spn_agent_pool_size.value(),
                min(self.spn_agent_max_rec.value(),
                    self.spn_agent_pool_size.value()),
                self.chk_agent_thinking.isChecked(),
            ],
        ]

    def _start_agent_backend(self, api_key, base_url, llm_model, temperature,
                             max_tokens, descriptor_top_n, thinking, base_dir):
        if self.agent_process is not None and self.agent_process.is_alive():
            return
        if getattr(self, "_agent_spawning", False):
            return
        self._agent_spawning = True
        self.agent_process = None
        self.agent_message_queue = Queue()
        self.agent_command_queue = Queue()

        scroll_bar = self.scl_agent_chat.verticalScrollBar()
        try:
            scroll_bar.valueChanged.disconnect(self.on_chat_scrolled)
        except Exception:
            pass
        scroll_bar.valueChanged.connect(self.on_chat_scrolled)

        try:
            self.create_agent_process(
                self.agent_command_queue,
                self.agent_message_queue,
                self.agent_stop_event,
                api_key,
                base_url,
                llm_model,
                temperature,
                max_tokens,
                descriptor_top_n,
                thinking,
                base_dir,
            )
        finally:
            self._agent_spawning = False
        # A fresh worker has no analysis context: force the guide again.
        self.has_completed_initial_analysis = False

    def send_agent_message(self, allow_empty: bool = False) -> None:
        for _ in range(50):
            if self.agent_message_queue.empty():
                break
            self.on_agent_queue_tick()

        if self.is_agent_running:
            self._notify("Agent is running. Please wait or click STOP first.", "warning")
            return

        text = self.txt_agent_input.toPlainText().strip()
        if (not text and not allow_empty
                and self.has_completed_initial_analysis):
            self._notify("Please enter a message.", "warning")
            return

        self.is_agent_reply_finished = False
        self.agent_stop_event.clear()
        self.current_think_box = None
        self.current_reply_bubble = None
        self.latest_report_text = ""

        api_key = self.txt_agent_api_key.toPlainText().strip()
        base_url = self.txt_agent_base_url.toPlainText().strip()
        llm_model = self.txt_agent_model_name.toPlainText().strip()
        temperature = self.dsp_agent_temperature.value()
        max_tokens = self.spn_agent_max_tokens.value()
        descriptor_top_n = self.spn_agent_descriptor_top_k.value()
        thinking = self.chk_agent_thinking.isChecked()
        models_path = os.path.join(self.get_base_dir(), "ml_models")
        agent_model_sel = self.cmb_agent_shap_model.currentText().strip()
        if not agent_model_sel:
            models = [m["stem"] for m in _model_list(models_path)]
            if models:
                agent_model_sel = models[0]
                self.cmb_agent_shap_model.setCurrentText(agent_model_sel)
        if agent_model_sel.lower() == "optimal":
            agent_model_sel = (self.ml_optimal_model_file
                               or self.ml_optimal_model)
        agent_meta = _model_meta(models_path, agent_model_sel)
        train_size = (float(agent_meta["split"]) if agent_meta else 0.8)
        random_state = (int(agent_meta["seed"]) if agent_meta else 42)
        base_dir = self.temp_dir
        checked = self.btn_group_agent_fitting_type.checkedButton()
        fitting_model = (checked.text().lower() if checked is not None
                         else "gam")
        substructure_top_k = self.spn_agent_substructure_top_k.value()
        pool_size = (self.spn_agent_pool_size.value()
                     if self.spn_agent_pool_size is not None else 20)
        max_rec = (self.spn_agent_max_rec.value()
                   if self.spn_agent_max_rec is not None else 15)

        if not self.has_completed_initial_analysis:
            env = self._guide_environment()
            if not env["api"]:
                self._notify(
                    "Agent guide needs API settings (key / base / model).",
                    "warning")
                self.append_state_log("warning")
                try:
                    self.toggle_agent_settings()
                except Exception:
                    pass
                return
            self._notify("Guided setup is starting...", "running")
            self.is_agent_running = True
            self.agent_timer.stop()
            self.agent_timer.setInterval(300)
            self.agent_timer.start()
            self._set_task_running(
                self.btn_agent_send,
                self.stop_agent,
                running_text=None,
                running_qss=self.AGENT_STOP_BUTTON_QSS,
                icon=QIcon(":/icons/stop.svg"),
                icon_size=QSize(18, 18),
            )
            self._start_agent_backend(api_key, base_url, llm_model,
                                      temperature, max_tokens, descriptor_top_n,
                                      thinking, base_dir)
            self._guide_begin(None)
            return

        str_ok = bool(
            api_key.strip()
            and base_url.strip()
            and llm_model.strip()
            and agent_model_sel.strip()
            and fitting_model.strip()
        )
        num_ok = bool(
            temperature is not None
            and max_tokens is not None
            and descriptor_top_n is not None
            and train_size is not None
            and random_state is not None
            and substructure_top_k is not None
        )
        if not (str_ok and num_ok):
            if not self.has_completed_initial_analysis:
                if not self._guide_environment()["api"]:
                    self._notify(
                        "Agent guide needs API settings (key / base / model).",
                        "warning")
                    self.append_state_log("warning")
                    try:
                        self.toggle_agent_settings()
                    except Exception:
                        pass
                    return
            else:
                self._notify("Please complete the setup first!", "warning")
                return

        if max_rec > pool_size:
            self._notify("Max recommendations must not exceed the pool size "
                f"({max_rec} > {pool_size}).", "error")
            return

        self._notify("Agent is running...", "running")
        self._update_agent_busy()
        self.is_agent_running = True
        self.pbar_main.setValue(0)
        self.agent_timer.stop()
        self.agent_timer.setInterval(300)
        self.agent_timer.start()

        self._start_agent_backend(api_key, base_url, llm_model, temperature,
                                  max_tokens, descriptor_top_n, thinking,
                                  base_dir)

        self._set_task_running(
            self.btn_agent_send,
            self.stop_agent,
            running_text=None,
            running_qss=self.AGENT_STOP_BUTTON_QSS,
            icon=QIcon(":/icons/stop.svg"),
            icon_size=QSize(18, 18),

        )

        if not self.has_completed_initial_analysis:
            self._guide_begin(None)
            return

        init_payload = self._agent_init_payload()
        if not self.has_completed_initial_analysis:
            if init_payload is not None:
                self._guide_begin(init_payload)
        else:
            if not text:
                self._guide_begin(None)
                return
            self.agent_command_queue.put(["conv", [text, thinking]])
            self.txt_agent_input.clear()
            self.add_user_message(text)

    def on_agent_queue_tick(self) -> None:
        MAX_MSGS = 60
        changed = False
        processed = 0
        queue_drained = False

        while processed < MAX_MSGS:
            try:
                message = str(self.agent_message_queue.get_nowait())
            except queue.Empty:
                queue_drained = True
                break
            processed += 1

            lowered = message.lower()
            if self._guide_handle_message(message):
                changed = True
                continue
            if lowered.startswith(self.MSG_PREFIX_THINK):
                if self.agent_stop_event.is_set():
                    continue
                if self.current_think_box is None:
                    self.current_reply_bubble = None
                    self.current_think_box = self.add_think_box("")
                self.current_think_box.append(message[len(self.MSG_PREFIX_THINK):])
                changed = True

            elif lowered.startswith(self.MSG_PREFIX_REPLY):
                if self.agent_stop_event.is_set():
                    continue
                if self.current_reply_bubble is None:
                    if isinstance(self.current_think_box, ThinkBox):
                        try:
                            self.current_think_box.end_stream(auto_collapse=True)
                        except Exception:
                            pass
                    self.current_think_box = None
                    self.current_reply_bubble = self.add_reply_message("")
                    self.latest_report_text = ""
                chunk = message[len(self.MSG_PREFIX_REPLY):]
                self.current_reply_bubble.append(chunk)
                self.latest_report_text += chunk
                changed = True

            elif lowered.startswith(self.MSG_PREFIX_INIT):
                self.has_completed_initial_analysis = True
                self.is_agent_reply_finished = False
                self.txt_agent_input.setPlaceholderText(
                    "Input message, press Enter to send, Shift+Enter for line break..."
                )
                self.txt_agent_input.setEnabled(True)

            elif lowered.startswith(self.MSG_PREFIX_END):
                self.agent_stop_event.clear()
                self.is_agent_reply_finished = True
                self._guide_step_finished("agent")

            elif lowered.startswith(self.MSG_PREFIX_ERROR):
                error_text = message[len(self.MSG_PREFIX_ERROR):]
                self._notify(error_text, "error")
                pending = getattr(self, "_guide_pending", None)
                if pending is not None and pending.get("kind") == "agent":
                    self._guide_task_failed(error_text)

            elif lowered.startswith(self.MSG_PREFIX_PROGRESS):
                try:
                    self.pbar_main.setValue(
                        float(message[len(self.MSG_PREFIX_PROGRESS):]) * 100
                    )
                except ValueError:
                    pass

            else:
                self._notify(f"Unknown message: {message}", "unknown")

        if changed and getattr(self, "_auto_scroll", True):
            self.scroll_to_bottom()

        if processed == MAX_MSGS:
            QTimer.singleShot(0, self.on_agent_queue_tick)
            return

        if self.is_agent_reply_finished and queue_drained:
            self.is_agent_reply_finished = False

            if isinstance(self.current_think_box, ThinkBox):
                self.current_think_box.finalize()
            if isinstance(self.current_reply_bubble, MessageBubble):
                self.current_reply_bubble.finalize()
                reply_text = self.current_reply_bubble.text()
                if "# MSEC Analysis Report" in reply_text:
                    self.current_report_md = reply_text
                    self.txt_report_content.setHtml(
                        format_markdown_to_styled_html(reply_text))
                    self.current_reply_bubble.add_bottom_button(
                        "Save Report",
                        lambda *args, t=reply_text: self.save_agent_report(t),
                    )

            self.current_think_box = None
            self.current_reply_bubble = None

            if (getattr(self, "_guide_active", False)
                    or (getattr(self, "_guide_closing", False)
                        and not getattr(self, "_guide_model_summary", False))):
                if hasattr(self, "_guide_analysis_running"):
                    self._guide_analysis_running = False
                self._update_agent_busy()
                return

            self._set_task_idle(
                self.btn_agent_send,
                self.send_agent_message,
                idle_text=None,
                idle_qss=self.AGENT_SEND_BUTTON_QSS,
                icon=QIcon(":/icons/send"),
                icon_size=QSize(28, 28),
            )

            self.agent_timer.stop()
            self.is_agent_running = False
            if hasattr(self, "_guide_analysis_running"):
                self._guide_analysis_running = False
            if not getattr(self, "_guide_active", False):
                self._close_guide_think_box()
            self._update_agent_busy()

    # ==================================================================
    # Status indicator and state log
    # ==================================================================
    def _page_tag(self) -> str:
        stack = getattr(self, "stk_main", None)
        page = stack.currentWidget() if stack is not None else None
        name = page.objectName() if page is not None else ""
        if name.startswith("pg_"):
            name = name[3:]
        titles = {
            "home": "Home", "data": "Data", "mol": "Mol. Calc.",
            "ml": "ML", "dl": "DL", "eval": "Analysis",
            "agent": "Agent", "pred": "Prediction", "rank": "Ranking",
            "state_log": "State Log", "report": "Report",
        }
        return titles.get(name, name.replace("_", " ").title() or "App")

    def _elide_status(self, message: str) -> str:
        widget = getattr(self, "txt_status_message", None)
        if widget is None:
            return message
        width = max(widget.width() - 34, 60)
        return widget.fontMetrics().elidedText(
            message, Qt.TextElideMode.ElideRight, width)

    def _flash_error(self) -> None:
        widget = getattr(self, "txt_status_message", None)
        if widget is None:
            return
        if not hasattr(self, "_status_default_sheet"):
            self._status_default_sheet = widget.styleSheet()
        widget.setStyleSheet(
            self._status_default_sheet
            + "QPlainTextEdit { color: #ff9aa2; font-weight: 600; }")
        QTimer.singleShot(2400, lambda: widget.setStyleSheet(
            getattr(self, "_status_default_sheet", "")))

    def _notify(self, message: str, state: str = "normal") -> None:
        lowered = message.lower()
        if state == "normal" and any(
                key in lowered for key in ("running", "in progress", "started")):
            state = "running"

        if not hasattr(self, "_status_error_active"):
            self._status_error_active = False
        if not hasattr(self, "_progress_token"):
            self._progress_token = 0
        if state == "error":
            self._status_error_active = True
            self._flash_error()
        elif state == "normal" and any(
                key in lowered for key in ("completed", "saved", "ready",
                                           "finished", "loaded", "merged", "done")):
            self._status_error_active = False
        elif self._status_error_active and state in ("normal", "running"):
            state = "error"

        self._progress_token += 1
        self._status_full_text = message
        self.txt_status_message.setPlainText(self._elide_status(message))
        self.txt_status_message.setToolTip(
            f"{message}\n{self._page_tag()}  |  Click to open the state log")
        self.set_state(state)

    def toggle_background(self) -> None:
        self._solid_background = not self._solid_background
        self.central_widget.setStyleSheet(
            self._solid_central_sheet if self._solid_background
            else self._glass_central_sheet)
        if getattr(self, "frame_main", None) is not None:
            self.frame_main.setStyleSheet(
                self._solid_frame_sheet if self._solid_background
                else self._glass_frame_sheet)
        if getattr(self, "btn_bg_toggle", None) is not None:
            self.btn_bg_toggle.setText(
                chr(0x25A6) if self._solid_background else chr(0x25A7))

    def _finish_progress(self) -> None:
        self._progress_token += 1
        token = self._progress_token
        self.pbar_main.setValue(100)
        QTimer.singleShot(900, lambda: self._reset_progress(token))

    def _reset_progress(self, token: int) -> None:
        if token == self._progress_token:
            self.pbar_main.setValue(0)

    def set_state(self, state: str) -> None:
        """Show exactly one of the five status labels and log the transition."""
        state_map = {
            "normal": self.lbl_status_normal,
            "running": getattr(self, "lbl_status_running", None),
            "error": self.lbl_status_error,
            "warning": self.lbl_status_warning,
            "unknown": self.lbl_status_unknown,
        }
        for label in state_map.values():
            if label is not None:
                label.setVisible(False)
        target = state_map.get(state)
        if target is not None:
            target.setVisible(True)
        anim = getattr(self, "_running_anim", None)
        if anim is not None:
            if state == "running":
                anim.start()
            else:
                anim.stop()
        self.append_state_log(state)

    def show_state_log(self) -> None:
        current = self.stk_main.currentWidget()
        if current is not None and current is not self.pg_state_log:
            self._previous_page = current
        self.stk_main.setCurrentWidget(self.pg_state_log)

    def close_state_log(self) -> None:
        target = getattr(self, "_previous_page", None)
        if target is None:
            target = self.pg_home
        self.stk_main.setCurrentWidget(target)

    def _format_log_entry(self, entry) -> str:
        page = entry.get("page") or ""
        suffix = (f' <span style="color:#7f8ea8;">\u00b7 {page}</span>'
                  if page else "")
        count = entry.get("count", 1)
        counter = (f' <span style="color:#9fb0c9;">(\u00d7{count})</span>'
                   if count > 1 else "")
        return (
            f'<span style="color:#9fb0c9;">[{entry["time"]}]</span> '
            f'<span style="color:{entry["color"]}; font-weight:bold;">'
            f'[{entry["label"]}]</span> '
            f'<span style="color:#dcdfe4;">{entry["message"]}</span>'
            f'{counter}{suffix}'
        )

    def append_state_log(self, state: str) -> None:
        """Append one timestamped, colour-coded line to the state log."""
        log_edit = getattr(self, "txt_state_log", None)
        if log_edit is None:
            return

        message = getattr(self, "_status_full_text", "").strip()
        if not message and getattr(self, "txt_status_message", None) is not None:
            message = self.txt_status_message.toPlainText().strip()
        if not message:
            message = "(no message)"

        color_map = {
            "normal": "#98c379",
            "running": "#61afef",
            "error": "#e06c75",
            "warning": "#e5c07b",
            "unknown": "#56b6c2",
        }
        name_map = {
            "normal": "INFO",
            "running": "RUN",
            "error": "ERROR",
            "warning": "WARN",
            "unknown": "UNKNOWN",
        }
        stamp = time.strftime("%H:%M:%S")
        timestamp = f"{stamp}.{int(time.time() * 1000) % 1000:03d}"

        entries = getattr(self, "_state_log_entries", None)
        if entries is None:
            entries = []
            self._state_log_entries = entries

        if (entries and entries[-1]["state"] == state
                and entries[-1]["message"] == message):
            entries[-1]["count"] = entries[-1].get("count", 1) + 1
            entries[-1]["time"] = timestamp
            self._render_state_log()
            return

        entry = {
            "state": state,
            "label": name_map.get(state, state.upper()),
            "color": color_map.get(state, "#dcdfe4"),
            "message": message.replace("&", "&amp;")
                              .replace("<", "&lt;").replace(">", "&gt;"),
            "time": timestamp,
            "count": 1,
            "page": self._page_tag(),
        }
        entries.append(entry)
        if len(entries) > 2000:
            del entries[:500]
            entries.append({
                "state": "warning",
                "label": "WARN",
                "color": "#e5c07b",
                "message": "older log entries were trimmed",
                "time": timestamp,
                "count": 1,
                "page": self._page_tag(),
            })
        combo = getattr(self, "cmb_state_filter", None)
        selected = combo.currentText() if combo is not None else "ALL"
        trimmed = len(entries) >= 2000
        if trimmed or selected not in ("ALL", entry["label"]):
            self._render_state_log()
            return
        cursor = log_edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not log_edit.document().isEmpty():
            cursor.insertBlock()
        cursor.insertHtml(self._format_log_entry(entry))
        log_edit.setTextCursor(cursor)
        bar = log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def clear_state_log(self) -> None:
        self._state_log_entries = []
        self._render_state_log()
        self._notify("State log cleared.")

    def _render_state_log(self) -> None:
        log_edit = getattr(self, "txt_state_log", None)
        if log_edit is None:
            return
        entries = getattr(self, "_state_log_entries", [])
        combo = getattr(self, "cmb_state_filter", None)
        selected = combo.currentText() if combo is not None else "ALL"
        matched = [
            entry for entry in entries
            if selected == "ALL" or entry["label"] == selected
        ][-600:]
        log_edit.setHtml(
            "<br>".join(self._format_log_entry(entry) for entry in matched))
        bar = log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def update_system_usage(self) -> None:
        cpu_usage = psutil.cpu_percent(interval=None)
        self.pbar_cpu.setValue(cpu_usage)
        self._gpu_tick = getattr(self, "_gpu_tick", 0) + 1
        if self._gpu_tick % 4 != 1:
            return
        import GPUtil
        try:
            gpus = GPUtil.getGPUs()
        except Exception:
            gpus = []
        if gpus:
            total_load = sum(gpu.load for gpu in gpus)
            self.pbar_gpu.setValue(total_load / len(gpus) * 100)
            self.pbar_gpu.setVisible(True)
        else:
            self.pbar_gpu.setValue(0)
            self.pbar_gpu.setVisible(False)

    # ==================================================================
    # Button state machine
    # ==================================================================
    def _set_button_state(
        self,
        button: QPushButton,
        *,
        text: Optional[str] = None,
        callback=None,
        qss: Optional[str] = None,
        icon: Optional[QIcon] = None,
        icon_size: Optional[QSize] = None,
        enabled: bool = True,
    ) -> None:
        if callback is not None:
            try:
                button.clicked.disconnect()
            except Exception:
                pass
            button.clicked.connect(callback)
        if text is not None:
            button.setText(text)
        if qss is not None:
            button.setStyleSheet(qss)
        if icon is not None:
            button.setIcon(icon)
            if icon_size is not None:
                button.setIconSize(icon_size)
        button.setEnabled(enabled)

    def _set_task_running(
        self,
        button: QPushButton,
        stop_callback,
        *,
        running_text: Optional[str] = "STOP",
        running_qss: Optional[str] = None,
        icon: Optional[QIcon] = None,
        icon_size: Optional[QSize] = None,
    ) -> None:
        self._set_button_state(
            button,
            text=running_text,
            callback=stop_callback,
            qss=running_qss or self.STOP_BUTTON_QSS,
            icon=icon,
            icon_size=icon_size,
        )

    def _set_task_idle(
        self,
        button: QPushButton,
        start_callback,
        *,
        idle_text: Optional[str] = "START",
        idle_qss: Optional[str] = None,
        icon: Optional[QIcon] = None,
        icon_size: Optional[QSize] = None,
    ) -> None:
        self._set_button_state(
            button,
            text=idle_text,
            callback=start_callback,
            qss=idle_qss or self.START_BUTTON_QSS,
            icon=icon,
            icon_size=icon_size,
        )

    def _set_pair_running(self, start_button: QPushButton, stop_button: QPushButton) -> None:
        start_button.setEnabled(False)
        start_button.setText("Running")
        stop_button.setEnabled(True)
        stop_button.setText("STOP")

    def _set_pair_loading(self, start_button: QPushButton, stop_button: QPushButton) -> None:
        start_button.setEnabled(False)
        start_button.setText("Running")
        stop_button.setEnabled(False)
        stop_button.setText("STOP")

    def _set_pair_idle(self, start_button: QPushButton, stop_button: QPushButton) -> None:
        start_button.setEnabled(True)
        start_button.setText("START")
        stop_button.setEnabled(False)
        stop_button.setText("STOP")

    def check_ml_inputs(self, action: str = "start") -> bool:
        path = os.path.join(self.get_base_dir(), "ml_inputs.csv")
        if os.path.isfile(path):
            return True

        self._show_info_dialog(
            "Merged dataset required",
            "<div style=\"font-family: 'Consolas'; font-size: 13px; "
            "color: #b8c2d6; line-height: 1.5;\">"
            "<b style='color:#e8eef8;'>ml_inputs.csv</b> was not found in "
            "the runtime folder.<br>"
            f"Please open the <i>Data</i> page, select the datasets and click "
            f"<b style='color:#e8eef8;'>MERGE</b> before you {action}."
            "</div>",
            buttons=("Ok",),
            min_width=480,
        )
        self.txt_status_message.setPlainText(
            "ml_inputs.csv not found — please go to the Data page and click MERGE first.", "warning")
        return False

    # ==================================================================
    # SMILES validation and metadata dialogs
    # ==================================================================
    @staticmethod
    def is_valid_smiles(smiles: Optional[str]) -> tuple[bool, str]:
        if smiles is None:
            return False, "SMILES is none."
        cleaned = "".join(smiles.split())
        if not cleaned:
            return False, "SMILES is none."
        mol = Chem.MolFromSmiles(cleaned)
        if mol is None:
            return False, "SMILES is illegal."
        if mol.GetNumAtoms() == 0:
            return False, "SMILES contains no atoms"
        return True, ""

    def validate_mol_smiles(self) -> None:
        valid: list[str] = []
        invalid: list[tuple[int, str, str]] = []
        seen: set[str] = set()

        for lineno, line in enumerate(self.txt_mol_smiles.toPlainText().splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            ok, err = self.is_valid_smiles(stripped)
            if not ok:
                invalid.append((lineno, stripped, err))
            elif stripped not in seen:
                seen.add(stripped)
                valid.append(stripped)

        self.valid_smiles_list = valid
        self.invalid_smiles_lines = invalid

        self.lbl_mol_counts.setText(
            f"<span style='color:#98c379;'>Valid - {len(valid)}</span> "
            f" | "
            f"<span style='color:#e06c75;'>Invalid - {len(invalid)}</span>"
        )

        document = self.txt_mol_smiles.document()
        selections: list[QTextEdit.ExtraSelection] = []
        for lineno, _, _ in invalid:
            block = document.findBlockByNumber(lineno - 1)
            if not block.isValid():
                continue
            sel = QTextEdit.ExtraSelection()
            sel.format.setBackground(QColor(224, 108, 117, 60))
            sel.format.setProperty(QTextFormat.FullWidthSelection, True)
            sel.cursor = QTextCursor(block)
            selections.append(sel)
        try:
            self.txt_mol_smiles.setExtraSelections(selections)
        except AttributeError:
            pass

        if invalid:
            self._notify(f"Detected {len(invalid)} invalid molecules.", "warning")
        elif valid:
            self._notify(f"Identified {len(valid)} valid molecules.")

    def import_mol_smiles_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose SMILES CSV", self.get_base_dir(), "CSV (*.csv)"
        )
        if not path:
            return
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            self._notify(f"Read failed: {exc}", "error")
            return

        candidates = ("SMILES", "smiles", "Smiles", "canonical_smiles")
        column = next(
            (c for c in candidates if c in df.columns), df.columns[0]
        )
        self.txt_mol_smiles.setPlainText(
            "\n".join(str(x).strip() for x in df[column].dropna())
        )

    def export_mol_smiles_csv(self) -> None:
        if not self.valid_smiles_list:
            self._notify("No valid molecules to export.", "warning")
            return

        n = len(self.valid_smiles_list)
        dialog = QDialog(self)
        dialog.setWindowTitle("Metadata for Export")
        dialog.resize(820, 480)
        dialog.setStyleSheet(self.DIALOG_QSS)
        layout = QVBoxLayout(dialog)
        table = self._build_metadata_table(self.valid_smiles_list, dialog)
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted:
            return

        sym_values, chain_values, het_values = self._read_metadata_table(table, n)
        new_rows = pd.DataFrame({
            "SMILES": self.valid_smiles_list,
            "Symmetric": sym_values,
            "Chain_length": chain_values,
            "HeteroEndFrag": het_values,
        })
        csv_path = os.path.join(self.get_base_dir(), "SMILES.csv")
        columns = ["SMILES", "Symmetric", "Chain_length", "HeteroEndFrag"]
        if os.path.isfile(csv_path):
            try:
                old = pd.read_csv(csv_path)
                for col in columns:
                    if col not in old.columns:
                        old[col] = None
                merged = pd.concat([old[columns], new_rows], ignore_index=True)
            except Exception:
                merged = new_rows
        else:
            merged = new_rows
        merged.to_csv(csv_path, index=False)
        self._notify(f"Appended {n} molecules to {csv_path}")

    def _build_metadata_table(self, smiles_list: list[str], parent: Optional[QWidget] = None) -> QTableWidget:
        n = len(smiles_list)
        table = QTableWidget(n, 4, parent)
        table.setHorizontalHeaderLabels(
            ["SMILES", "Symmetric", "Chain_length", "HeteroEndFrag"]
        )
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)

        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)

        for row, smiles in enumerate(smiles_list):
            item = QTableWidgetItem(smiles)
            item.setFlags(Qt.ItemIsEnabled)
            table.setItem(row, 0, item)

            sym_combo = QComboBox()
            sym_combo.addItems(["1", "0"])
            sym_combo.setCurrentIndex(0)
            table.setCellWidget(row, 1, sym_combo)

            chain_spin = QSpinBox()
            chain_spin.setRange(1, 20)
            chain_spin.setValue(1)
            table.setCellWidget(row, 2, chain_spin)

            het_combo = QComboBox()
            het_combo.addItems(["0", "1"])
            het_combo.setCurrentIndex(0)
            table.setCellWidget(row, 3, het_combo)
        return table

    def _read_metadata_table(
        self, table: QTableWidget, row_count: int
    ) -> tuple[list[int], list[int], list[int]]:
        sym_values, chain_values, het_values = [], [], []
        for row in range(row_count):
            sym_values.append(int(table.cellWidget(row, 1).currentText()))
            chain_values.append(table.cellWidget(row, 2).value())
            het_values.append(int(table.cellWidget(row, 3).currentText()))
        return sym_values, chain_values, het_values

    def _load_smiles_metadata(self) -> dict[str, dict]:
        base = self.get_base_dir()
        for name in ("SMILES.csv", "smiles.csv", "Smiles.csv"):
            csv_path = os.path.join(base, name)
            if os.path.isfile(csv_path):
                break
        else:
            return {}

        try:
            df = pd.read_csv(csv_path)
        except Exception:
            return {}
        if "SMILES" not in df.columns:
            return {}

        metadata: dict[str, dict] = {}
        for _, row in df.iterrows():
            smiles = str(row.get("SMILES", "")).strip()
            if not smiles:
                continue
            try:
                sym = int(row["Symmetric"]) if pd.notna(row.get("Symmetric")) else 0
            except Exception:
                sym = 0
            try:
                chain = int(row["Chain_length"]) if pd.notna(row.get("Chain_length")) else 1
            except Exception:
                chain = 1
            try:
                het = int(row["HeteroEndFrag"]) if pd.notna(row.get("HeteroEndFrag")) else 0
            except Exception:
                het = 0
            metadata[smiles] = {
                "Symmetric": sym,
                "Chain_length": chain,
                "HeteroEndFrag": het,
            }
        return metadata

    def _append_smiles_metadata_csv(self, rows: list[list]) -> None:
        columns = ["SMILES", "Symmetric", "Chain_length", "HeteroEndFrag"]
        new_df = pd.DataFrame(rows, columns=columns)
        base = self.get_base_dir()
        csv_path = os.path.join(base, "SMILES.csv")
        for name in ("SMILES.csv", "smiles.csv", "Smiles.csv"):
            candidate = os.path.join(base, name)
            if os.path.isfile(candidate):
                csv_path = candidate
                break
        if os.path.isfile(csv_path):
            try:
                old = pd.read_csv(csv_path)
                for col in columns:
                    if col not in old.columns:
                        old[col] = None
                new_df = pd.concat([old[columns], new_df], ignore_index=True)
            except Exception:
                pass
        new_df.to_csv(csv_path, index=False)

    def prompt_missing_smiles_metadata(self, smiles_list: list[str]):
        dialog = QDialog(self)
        dialog.setWindowTitle("Missing SMILES Metadata")
        dialog.resize(820, 420)
        dialog.setStyleSheet(self.DIALOG_QSS)
        layout = QVBoxLayout(dialog)

        tip = QLabel(
            "The following SMILES were not found in SMILES.csv. "
            "Please fill in their metadata:"
        )
        tip.setWordWrap(True)
        layout.addWidget(tip)

        table = self._build_metadata_table(smiles_list, dialog)
        layout.addWidget(table)

        append_checkbox = QCheckBox("Append these entries to SMILES.csv")
        append_checkbox.setChecked(True)
        layout.addWidget(append_checkbox)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() != QDialog.Accepted:
            return None, False
        sym_values, chain_values, het_values = self._read_metadata_table(
            table, len(smiles_list)
        )
        filled = {
            smiles: {"Symmetric": sym, "Chain_length": chain, "HeteroEndFrag": het}
            for smiles, sym, chain, het in zip(
                smiles_list, sym_values, chain_values, het_values
            )
        }
        return filled, append_checkbox.isChecked()

    # ==================================================================
    # Molecular calculation
    # ==================================================================
    def start_mol_calc(self) -> None:
        if self.mol_calc_process is not None and self.mol_calc_process.is_alive():
            self._notify("MolCalc already running.", "warning")
            return

        if not self.valid_smiles_list:
            self._notify("No valid SMILES. Please input molecules first.", "warning")
            return

        self._maybe_abort_guide_for_molcalc()

        smiles_df = pd.DataFrame({"SMILES": self.valid_smiles_list})
        self._init_mol_queue(self.valid_smiles_list)

        self.txt_mol_smiles.blockSignals(True)
        self.txt_mol_smiles.clear()
        self.txt_mol_smiles.blockSignals(False)
        self.mol_validate_timer.stop()
        self.valid_smiles_list = []
        self.invalid_smiles_lines = []
        self.lbl_mol_counts.setText(
            "<span style='color:#98c379;'>Valid - 0</span>"
            " | "
            "<span style='color:#e06c75;'>Invalid - 0</span>"
        )

        method = self.cmb_mol_method.currentText().strip()
        basis_set = self.cmb_mol_basis.currentText().strip()
        opt = self.chk_mol_opt.isChecked()
        freq = self.chk_mol_freq.isChecked()
        tightscf = self.chk_mol_tightscf.isChecked()
        multithreading = self.chk_mol_multithread.isChecked()
        ncore = max(1, self.spn_mol_ncore.value())
        cpu_usage = self.dsp_mol_cpu.value()
        seed = 0xF00D

        self.mol_calc_output_dir = self.mol_calc_dir
        self.last_mol_calc_row_count = 0
        self.is_mol_table_dirty = False
        self.tbl_mol_results.setRowCount(0)
        self.tbl_mol_results.setColumnCount(0)

        self._notify("MolCalc is starting...")
        self._set_pair_running(self.btn_mol_start, self.btn_mol_stop)
        self.btn_mol_library.setEnabled(False)

        self.mol_calc_thread_obj = WorkerThread(
            lambda: self._create_mol_calc_process(
                smiles_df,
                self.mol_calc_output_dir,
                method,
                basis_set,
                opt,
                freq,
                tightscf,
                ncore,
                cpu_usage,
                multithreading,
                seed,
                self.mol_calc_message_queue,
            )
        )
        self.mol_calc_thread_obj.results.connect(self.on_mol_calc_started)
        self.mol_calc_thread_obj.finished.connect(self.mol_calc_thread_obj.deleteLater)
        self.mol_calc_thread_obj.start()

    @staticmethod
    def _create_mol_calc_process(
        smiles_df,
        output_dir,
        method,
        basis_set,
        opt,
        freq,
        tightscf,
        ncore,
        cpu_usage,
        multithreading,
        seed,
        message_queue,
    ) -> Process:
        process = Process(
            target=mol_calc_worker,
            args=(
                smiles_df, output_dir, method, basis_set, opt, freq,
                tightscf, ncore, cpu_usage, multithreading, seed, message_queue,
            ),
            daemon=True,
        )
        process.start()
        return process

    def on_mol_calc_started(self, process_obj: Process) -> None:
        self.mol_calc_process = process_obj
        self._notify("MolCalc is running...", "running")
        self.mol_calc_timer.start(2000)
        self.mol_calc_queue_timer.start(200)

    def on_mol_calc_tick(self) -> None:
        csv_path = os.path.join(self.mol_calc_output_dir, "mol_prop.csv")
        if os.path.isfile(csv_path):
            try:
                df = pd.read_csv(csv_path)
                if len(df) > self.last_mol_calc_row_count:
                    self._append_mol_calc_rows(df)
                    self.last_mol_calc_row_count = len(df)
                    self._notify(f"Completed: {len(df)} molecule(s)"
                    )
            except Exception:
                pass

        if self.mol_calc_process is not None and not self.mol_calc_process.is_alive():
            self.mol_calc_process.join()
            self.mol_calc_process = None
            self.mol_calc_timer.stop()
            if os.path.isfile(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    self._append_mol_calc_rows(df)
                except Exception:
                    pass
            self.on_mol_calc_finished("MolCalc task completed.")

    def on_mol_calc_queue_tick(self) -> None:
        latest_log: Optional[str] = None
        latest_progress: Optional[float] = None

        while True:
            try:
                message = self.mol_calc_message_queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            if message is None:
                continue
            text = str(message)
            if text.startswith("_progr"):
                try:
                    latest_progress = float(text[len("_progr"):])
                except ValueError:
                    pass
            else:
                latest_log = text
                if self.mol_queue_widget is not None:
                    parsed = self._parse_mol_status(text)
                    if parsed is not None:
                        smiles, status, thread_id = parsed
                        self.mol_queue_widget.update_status(smiles, status, thread_id)

        if latest_log is not None:
            self.txt_status_message.setPlainText(latest_log)
        if latest_progress is not None:
            self.pbar_main.setValue(int(latest_progress * 100))

    def stop_mol_calc(self) -> None:
        if self.mol_calc_process is not None:
            try:
                pid = self.mol_calc_process.pid
                parent = psutil.Process(pid)
                for child in parent.children(recursive=True):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                try:
                    parent.kill()
                    parent.wait(timeout=3)
                except psutil.NoSuchProcess:
                    pass
            except psutil.NoSuchProcess:
                pass
            except Exception:
                try:
                    self.mol_calc_process.terminate()
                except Exception:
                    pass
            self.mol_calc_process.join(timeout=2)
            self.mol_calc_process = None

        for exe in ("orca.exe", "orca_2mkl.exe", "multiwfn.exe"):
            try:
                subprocess.run(
                    ["taskkill", "/F", "/IM", exe],
                    capture_output=True,
                    timeout=3,
                )
            except Exception:
                pass

        self.mol_calc_timer.stop()
        self.mol_calc_queue_timer.stop()
        self._clear_mol_queue()
        self.on_mol_calc_finished("MolCalc stopped.")

    def on_mol_calc_finished(self, message: str) -> None:
        self._set_pair_idle(self.btn_mol_start, self.btn_mol_stop)
        self.btn_mol_library.setEnabled(True)
        self.txt_status_message.setPlainText(message)
        self.mol_calc_queue_timer.stop()
        self._clear_mol_queue()

    @staticmethod
    def _parse_mol_status(raw: str):
        if not raw:
            return None
        thread_id = None
        text = raw
        if text.startswith("[T"):
            end = text.find("]")
            if end > 0:
                thread_id = text[2:end]
                text = text[end + 1:].lstrip()

        if text.startswith("[ORCA]"):
            rest = text[6:].strip()
            for tag, status in (
                ("Start", "orca"),
                ("Done", None),
                ("Timeout", "error"),
                ("Failed", "error"),
            ):
                if rest.startswith(tag):
                    smiles = rest[len(tag):].strip()
                    if tag == "Failed":
                        smiles = smiles.split(":", 1)[0].strip()
                    if status is None:
                        return None
                    return smiles, status, thread_id

        if text.startswith("[Prop]"):
            rest = text[6:].strip()
            for tag, status in (("Start", "prop"), ("Done", "done"), ("Skip", "done")):
                if rest.startswith(tag):
                    smiles = rest[len(tag):].strip()
                    if tag == "Skip":
                        smiles = smiles.split("—", 1)[0].strip()
                    return smiles, status, None

        if text.startswith("[Skip]"):
            return None
        return None

    def _init_mol_queue(self, smiles_list: list[str]) -> None:
        container = self.frm_mol_queue
        if container is None:
            print("[MolQueue] FAILED: frm_mol_queue not found in .ui")
            return

        old_layout = container.layout()
        if old_layout is None:
            old_layout = QVBoxLayout(container)
            old_layout.setContentsMargins(0, 0, 0, 0)
            old_layout.setSpacing(0)
        else:
            while old_layout.count():
                item = old_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.setParent(None)
                    widget.deleteLater()

        scroll = QScrollArea(container)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        inner_layout = QHBoxLayout(inner)
        inner_layout.setContentsMargins(0, 0, 0, 0)
        inner_layout.setSpacing(0)

        self.mol_queue_widget = MolQueueWidget(smiles_list, inner)
        inner_layout.addWidget(self.mol_queue_widget)
        scroll.setWidget(inner)
        old_layout.addWidget(scroll)
        container.setFixedHeight(44)
        container.show()

    def _clear_mol_queue(self) -> None:
        if self.mol_queue_widget is not None:
            animations = getattr(self.mol_queue_widget, "_animations", None)
            if animations is not None:
                for anim in list(animations):
                    try:
                        anim.stop()
                    except Exception:
                        pass
                animations.clear()

        container = self.frm_mol_queue
        if container is not None:
            container.hide()
            layout = container.layout()
            if layout is not None:
                while layout.count():
                    item = layout.takeAt(0)
                    widget = item.widget()
                    if widget is not None:
                        widget.setParent(None)
                        widget.deleteLater()
        self.mol_queue_widget = None

    def on_mol_table_item_changed(self, item: QTableWidgetItem) -> None:
        if getattr(self, "is_mol_table_loading", False):
            return
        if item is None:
            return
        self.is_mol_table_dirty = True
        self._notify("The table has been modified — right-click → Save to mol_prop.csv.", "warning")

    def on_mol_table_context_menu(self, pos) -> None:
        table = self.tbl_mol_results
        if table is None:
            return

        menu = self._make_menu(self)
        delete_action = menu.addAction("Delete selected row")
        menu.addSeparator()
        save_action = menu.addAction("Save to mol_prop.csv")
        delete_action.setEnabled(bool(table.selectedIndexes()))
        save_action.setEnabled(self.is_mol_table_dirty)

        action = menu.exec(table.viewport().mapToGlobal(pos))
        if action is delete_action:
            rows = sorted(
                {index.row() for index in table.selectedIndexes()}, reverse=True
            )
            body = (
                "<div style=\"font-family: 'Consolas'; font-size: 13px; "
                "color: #b8c2d6;\">"
                f"Are you sure you want to delete the selected {len(rows)} items?"
                "</div>"
            )
            if self._show_info_dialog(
                "Confirm deletion",
                body,
                icon=QStyle.SP_MessageBoxQuestion,
                buttons=("No", "Yes"),
                default_button="No",
                min_width=400,
            ) != QDialog.Accepted:
                return
            for row in rows:
                table.removeRow(row)
            self.is_mol_table_dirty = True
            self._notify("Deleted lines, remember to save.", "warning")
        elif action is save_action:
            self.save_mol_table()

    def save_mol_table(self) -> None:
        table = self.tbl_mol_results
        column_count = table.columnCount()
        if column_count == 0:
            return
        headers = [
            table.horizontalHeaderItem(j).text()
            if table.horizontalHeaderItem(j)
            else f"col{j}"
            for j in range(column_count)
        ]
        data = []
        for i in range(table.rowCount()):
            row = [
                table.item(i, j).text() if table.item(i, j) else ""
                for j in range(column_count)
            ]
            data.append(row)
        df = pd.DataFrame(data, columns=headers)
        csv_path = os.path.join(self.mol_calc_dir, "mol_prop.csv")
        try:
            df.to_csv(csv_path, index=False)
        except Exception as exc:
            self._notify(f"Save failed: {exc}", "error")
            return
        self.is_mol_table_dirty = False
        self.last_mol_calc_row_count = len(df)
        self._notify(f"Saved {len(df)} rows to mol_prop.csv")

    def _append_mol_calc_rows(self, df: pd.DataFrame) -> None:
        if self.is_mol_table_dirty:
            return
        table = self.tbl_mol_results
        columns = list(df.columns)
        self.is_mol_table_loading = True
        try:
            current_headers = [
                table.horizontalHeaderItem(j).text()
                if table.horizontalHeaderItem(j)
                else ""
                for j in range(table.columnCount())
            ]
            if current_headers != columns:
                table.setColumnCount(len(columns))
                table.setHorizontalHeaderLabels(columns)
                table.setRowCount(0)
                start = 0
                header = table.horizontalHeader()
                header.setSectionResizeMode(QHeaderView.Interactive)
                for j, column in enumerate(columns):
                    if column == "SMILES":
                        table.setColumnWidth(j, 220)
                    elif column in ("METHOD", "BASIS"):
                        table.setColumnWidth(j, 120)
                    else:
                        table.setColumnWidth(j, 120)
            else:
                start = table.rowCount()

            for i in range(start, len(df)):
                row = table.rowCount()
                table.insertRow(row)
                for j, column in enumerate(columns):
                    table.setItem(row, j, QTableWidgetItem(str(df.iloc[i][column])))
        finally:
            self.is_mol_table_loading = False

    def open_molecule_library(self) -> None:
        csv_path = os.path.join(self.mol_calc_dir, "mol_prop.csv")
        if not os.path.isfile(csv_path):
            self._notify(f"mol_prop.csv not found at: {csv_path}", "warning")
            return
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            self._notify(f"Failed to read mol_prop.csv: {exc}", "error")
            return
        self.is_mol_table_dirty = False
        self.tbl_mol_results.setRowCount(0)
        self.tbl_mol_results.setColumnCount(0)
        self._append_mol_calc_rows(df)
        self.last_mol_calc_row_count = len(df)
        self._notify(f"Loaded mol_prop.csv: {len(df)} molecule(s)")

    # ==================================================================
    # Dataset assembly
    # ==================================================================
    def browse_experiment_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Experiment Dataset",
            self.get_base_dir(),
            "CSV Files (*.csv);;All Files (*)",
        )
        if path:
            self.txt_data_exp_path.setPlainText(path)

    def browse_smiles_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select SMILES Dataset",
            self.get_base_dir(),
            "CSV Files (*.csv);;All Files (*)",
        )
        if path:
            self.txt_data_smiles_path.setPlainText(path)

    def merge_datasets(self) -> None:
        exp_path = self.txt_data_exp_path.toPlainText().strip()
        smiles_path = self.txt_data_smiles_path.toPlainText().strip()

        if not exp_path or not os.path.isfile(exp_path):
            self._notify("Please select a valid experiment dataset file.", "warning")
            return
        if not smiles_path or not os.path.isfile(smiles_path):
            self._notify("Please select a valid SMILES dataset file.", "warning")
            return

        method = self.cmb_data_method.currentText().strip()
        basis = self.cmb_data_basis.currentText().strip()
        if not method or not basis:
            self._notify("Please select a method and basis set.", "warning")
            return

        try:
            exp_df = pd.read_csv(exp_path)
            smiles_df = pd.read_csv(smiles_path)
        except Exception as exc:
            self._notify(f"Failed to read input files: {exc}", "error")
            return
        exp_df.columns = [str(c).strip() for c in exp_df.columns]
        smiles_df.columns = [str(c).strip() for c in smiles_df.columns]

        required_exp = {
            "SAM_1", "SAM_2", "SAMs_ratio", "Bandgap",
            "Mixture", "MACl_additive", "PCE",
        }
        required_smiles = {"SMILES", "Symmetric", "Chain_length", "HeteroEndFrag"}
        missing_exp = required_exp - set(exp_df.columns)
        missing_smiles = required_smiles - set(smiles_df.columns)
        if missing_exp:
            self._notify(f"Experiment dataset is missing required columns: {sorted(missing_exp)}", "error")
            return
        if missing_smiles:
            self._notify(f"SMILES dataset is missing required columns: {sorted(missing_smiles)}", "error")
            return

        mol_prop_path = os.path.join(self.mol_calc_dir, "mol_prop.csv")
        filtered: Optional[pd.DataFrame] = None
        if os.path.isfile(mol_prop_path):
            try:
                mol_prop_df = pd.read_csv(mol_prop_path)
                mol_prop_df.columns = [str(c).strip() for c in mol_prop_df.columns]
                if {"SMILES", "METHOD", "BASIS"}.issubset(mol_prop_df.columns):
                    sub = mol_prop_df[
                        (mol_prop_df["METHOD"].astype(str).str.strip() == method)
                        & (mol_prop_df["BASIS"].astype(str).str.strip() == basis)
                    ].copy()
                    if not sub.empty:
                        sub["SMILES"] = sub["SMILES"].astype(str).str.strip()
                        filtered = sub
            except Exception:
                filtered = None

        available = set(filtered["SMILES"]) if filtered is not None else set()

        required_set: set[str] = set()
        for column in ("SAM_1", "SAM_2"):
            for value in exp_df[column].dropna().astype(str).str.strip():
                if value:
                    required_set.add(value)
        for value in smiles_df["SMILES"].dropna().astype(str).str.strip():
            if value:
                required_set.add(value)

        missing_smiles_list = sorted(required_set - available)

        if missing_smiles_list:
            accepted = self._ask_jump_to_mol_calc(
                n_missing=len(missing_smiles_list),
                missing_list=missing_smiles_list,
                method=method,
                basis=basis,
                no_entries=(filtered is None),
            )
            if accepted != QDialog.Accepted:
                self._notify("Merge cancelled by user.", "warning")
                if getattr(self, "_guide_pending", None) and                         self._guide_pending.get("kind") == "merge":
                    self._guide_task_failed(
                        "Merge cancelled: molecule properties are missing")
                return

            self.stk_main.setCurrentWidget(self.pg_mol)
            self.txt_mol_smiles.blockSignals(True)
            self.txt_mol_smiles.setPlainText("\n".join(missing_smiles_list))
            self.txt_mol_smiles.blockSignals(False)
            self.validate_mol_smiles()
            idx = self.cmb_mol_method.findText(method)
            if idx >= 0:
                self.cmb_mol_method.setCurrentIndex(idx)
            idx = self.cmb_mol_basis.findText(basis)
            if idx >= 0:
                self.cmb_mol_basis.setCurrentIndex(idx)
            if not self._is_mol_calc_settings_visible:
                self.toggle_mol_calc_settings()
            self._notify(f"Jumped to Molecular Calculation page. "
                f"{len(missing_smiles_list)} molecule(s) need to be computed "
                f"under {method}/{basis}.")
            if getattr(self, "_guide_pending", None) and                     self._guide_pending.get("kind") == "merge":
                self._guide_abort(
                    f"{len(missing_smiles_list)} molecules need MolCalc properties. "
                    "Molecule calculation can take a long time (hours to days), "
                    "so the guided setup stops here. Finish it on the Mol page, "
                    "then run the guide again.")
            return

        self.btn_data_merge.setEnabled(False)
        self.btn_data_merge.setText("Merging...")
        self._notify("Merging datasets, please wait...", "running")

        base_dir = self.get_base_dir()
        self.merge_thread_obj = WorkerThread(
            lambda: merge_worker(exp_df, smiles_df, filtered, base_dir)
        )
        self.merge_thread_obj.results.connect(self.on_merge_finished)
        self.merge_thread_obj.log.connect(self.on_merge_failed)
        self.merge_thread_obj.finished.connect(self.merge_thread_obj.deleteLater)
        self.merge_thread_obj.start()

    def on_merge_finished(self, result: Optional[dict]) -> None:
        self.btn_data_merge.setEnabled(True)
        self.btn_data_merge.setText("MERGE")
        if result is None or result.get("error"):
            error_message = (result or {}).get("error") or "Unknown error"
            self._notify(f"Merge failed: {error_message}", "error")
            self._guide_task_failed(error_message)
            return
        ml_inputs = result["ml_inputs"]
        dl_inputs = result["dl_inputs"]
        shown, total = self._display_merge_results(ml_inputs)
        preview = (f" Preview shows the first {shown} of {total} rows."
                   if shown < total else f" Preview shows all {total} rows.")
        self._guide_step_finished("merge")
        self._notify(f"Merge completed. ml_inputs: {ml_inputs.shape[0]}x{ml_inputs.shape[1]}, "
                     f"dl_inputs: {dl_inputs.shape[0]}x{dl_inputs.shape[1]}." + preview)

    def on_merge_failed(self, message: str) -> None:
        self.btn_data_merge.setEnabled(True)
        self.btn_data_merge.setText("MERGE")
        self._notify(f"Merge failed: {message}", "error")
        self._guide_task_failed(message)

    def _ask_jump_to_mol_calc(
        self,
        n_missing: int,
        missing_list: list[str],
        method: str,
        basis: str,
        no_entries: bool,
    ) -> int:
        if no_entries:
            body_html = (
                "<div style=\"font-family: 'Consolas'; font-size: 13px; "
                "color: #b8c2d6; line-height: 1.5;\">"
                "No records were found in <b style='color:#e8eef8;'>mol_prop.csv</b> for "
                f"<b style='color:#e8eef8;'>method={method}</b>, "
                f"<b style='color:#e8eef8;'>basis={basis}</b>.<br>"
                "Please compute the following molecules first:"
                "</div>"
            )
        else:
            body_html = (
                "<div style=\"font-family: 'Consolas'; font-size: 13px; "
                "color: #b8c2d6; line-height: 1.5;\">"
                f"<b style='color:#e8eef8;'>{n_missing}</b> molecule(s) are missing in "
                "<b style='color:#e8eef8;'>mol_prop.csv</b> under "
                f"<b style='color:#e8eef8;'>method={method}</b>, "
                f"<b style='color:#e8eef8;'>basis={basis}</b>.<br>"
                "Please compute them first:"
                "</div>"
            )

        preview = missing_list[:10]
        details_html = (
            "<div style='font-family: Consolas, monospace; font-size: 12px; "
            "color: #a8d0ff; background-color: #1e2a44; padding: 8px 10px; "
            "border-radius: 6px; line-height: 1.55;'>"
        )
        for smiles in preview:
            chunks = [smiles[i:i + 50] for i in range(0, len(smiles), 50)]
            smiles_display = "<br>&nbsp;&nbsp;&nbsp;&nbsp;".join(chunks)
            details_html += f"&nbsp;&nbsp;{smiles_display}<br>"
        if n_missing > len(preview):
            details_html += (
                f"<span style='color:#8b9bb4;'>... and "
                f"{n_missing - len(preview)} more</span>"
            )
        details_html += "</div>"

        ask_html = (
            "<div style=\"font-family: 'Consolas'; font-size: 13px; "
            "color: #b8c2d6;\">"
            "Do you want to jump to the <i>Molecular Calculation</i> page "
            "to compute them now?"
            "</div>"
        )

        return self._show_info_dialog(
            "Missing Molecule Properties",
            body_html,
            details_html=details_html,
            ask_html=ask_html,
            buttons=("No", "Yes"),
            default_button="No",
            min_width=540,
        )

    def _display_merge_results(self, df: pd.DataFrame,
                               max_rows: int = 500) -> tuple[int, int]:
        table = self.tbl_data_preview
        if table is None:
            return 0, 0
        table.setUpdatesEnabled(False)
        try:
            table.clear()
            table.setColumnCount(len(df.columns))
            table.setHorizontalHeaderLabels([str(c) for c in df.columns])
            n = min(len(df), max_rows)
            table.setRowCount(n)
            for i in range(n):
                for j, column in enumerate(df.columns):
                    value = df.iloc[i, j]
                    try:
                        text = (
                            f"{value:.6g}"
                            if isinstance(value, (float, np.floating))
                            else str(value)
                        )
                    except Exception:
                        text = str(value)
                    table.setItem(i, j, QTableWidgetItem(text))
        finally:
            table.setUpdatesEnabled(True)
        return n, len(df)

    def refresh_data_counts(self) -> None:
        label = getattr(self, "lbl_data_counts", None)
        if label is None:
            return

        exp_path = self.txt_data_exp_path.toPlainText().strip() if self.txt_data_exp_path else ""
        smiles_path = self.txt_data_smiles_path.toPlainText().strip() if self.txt_data_smiles_path else ""
        method = self.cmb_data_method.currentText().strip() if self.cmb_data_method else ""
        basis = self.cmb_data_basis.currentText().strip() if self.cmb_data_basis else ""

        if not exp_path or not smiles_path:
            label.setText(
                "<span style='color:#8b9bb4;'>"
                "Select experiment and SMILES datasets...</span>"
            )
            return

        def show_error(message: str) -> None:
            label.setText(f"<span style='color:#e06c75;'>{message}</span>")

        if not os.path.isfile(exp_path):
            show_error("Experiment dataset not found")
            return
        try:
            exp_df = pd.read_csv(exp_path)
        except Exception as exc:
            show_error(f"Failed to read experiment dataset: {exc}")
            return
        exp_df.columns = [str(c).strip() for c in exp_df.columns]

        if not os.path.isfile(smiles_path):
            show_error("SMILES dataset not found")
            return
        try:
            smiles_df = pd.read_csv(smiles_path)
        except Exception as exc:
            show_error(f"Failed to read SMILES dataset: {exc}")
            return
        smiles_df.columns = [str(c).strip() for c in smiles_df.columns]

        required_exp = {
            "SAM_1", "SAM_2", "SAMs_ratio", "Bandgap",
            "Mixture", "MACl_additive", "PCE",
        }
        required_smiles = {"SMILES", "Symmetric", "Chain_length", "HeteroEndFrag"}
        missing_exp = required_exp - set(exp_df.columns)
        missing_smiles = required_smiles - set(smiles_df.columns)

        if missing_exp or missing_smiles:
            if missing_exp and missing_smiles:
                show_error("Both datasets are missing required columns")
            elif missing_exp:
                show_error("Experiment dataset is missing required columns")
            else:
                show_error("SMILES dataset is missing required columns")
            return

        n_exp = len(exp_df)
        n_smiles = len(smiles_df)

        required_set: set[str] = set()
        for column in ("SAM_1", "SAM_2"):
            for value in exp_df[column].dropna().astype(str).str.strip():
                if value:
                    required_set.add(value)
        for value in smiles_df["SMILES"].dropna().astype(str).str.strip():
            if value:
                required_set.add(value)

        invalid_smiles: list[str] = []
        for smiles in required_set:
            ok, _ = self.is_valid_smiles(smiles)
            if not ok:
                invalid_smiles.append(smiles)
        if invalid_smiles:
            preview = "; ".join(invalid_smiles[:3])
            if len(invalid_smiles) > 3:
                preview += f"; ... (+{len(invalid_smiles) - 3})"
            show_error(f"Invalid SMILES ({len(invalid_smiles)}): {preview}")
            return

        available: set[str] = set()
        if method and basis:
            mol_prop_path = os.path.join(self.mol_calc_dir, "mol_prop.csv")
            if os.path.isfile(mol_prop_path):
                try:
                    mp = pd.read_csv(mol_prop_path)
                    mp.columns = [str(c).strip() for c in mp.columns]
                    if {"SMILES", "METHOD", "BASIS"}.issubset(mp.columns):
                        sub = mp[
                            (mp["METHOD"].astype(str).str.strip() == method)
                            & (mp["BASIS"].astype(str).str.strip() == basis)
                        ]
                        available = set(sub["SMILES"].astype(str).str.strip())
                except Exception:
                    available = set()

        n_ready = len(required_set & available) if available else 0
        n_missing = len(required_set) - n_ready
        miss_color = "#98c379" if n_missing == 0 else "#e06c75"
        parts = [
            f"<span style=\"color:#a8d0ff;\">Exp</span> <span style=\"color:#a8d0ff; font-weight:bold;\">{n_exp}</span>",
            f"<span style=\"color:#a8d0ff;\">SMILES</span> <span style=\"color:#a8d0ff; font-weight:bold;\">{n_smiles}</span>",
            f"<span style=\"color:#98c379;\">Ready</span> <span style=\"color:#98c379; font-weight:bold;\">{n_ready}</span>",
            f"<span style=\"color:{miss_color};\">Missing</span> <span style=\"color:{miss_color}; font-weight:bold;\">{n_missing}</span>",
        ]
        label.setText(" &nbsp;|&nbsp; ".join(parts))

    # ==================================================================
    # Machine-learning training
    # ==================================================================
    def on_algorithm_check_changed(self, item: QListWidgetItem) -> None:
        row = self.algorithm_list_widget.row(item)
        if row != 0:
            return
        self.algorithm_list_widget.blockSignals(True)
        if self.algorithm_list_widget.item(0).checkState() == Qt.Checked:
            for i in range(self.algorithm_list_widget.count() - 1):
                self.algorithm_list_widget.item(i + 1).setCheckState(Qt.Checked)
        elif self.algorithm_list_widget.item(0).checkState() == Qt.Unchecked:
            for i in range(self.algorithm_list_widget.count() - 1):
                self.algorithm_list_widget.item(i + 1).setCheckState(Qt.Unchecked)
        self.algorithm_list_widget.blockSignals(False)

    def start_ml_training(self) -> None:
        cv_scheme = self.cmb_ml_cv.currentText().strip()
        if cv_scheme != "Random" and not os.path.isfile("exp_data.csv"):
            self._notify(
                "exp_data.csv is missing; Composition, Pair and LOMO CV need it.",
                "error")
            return
        if self.ml_process and self.ml_process.is_alive():
            return
        if not self.check_ml_inputs("train ML models"):
            return

        self._set_pair_loading(self.btn_ml_start, self.btn_ml_stop)
        self._notify("ML process has been started and is now executing...", "running")
        self.txt_ml_log.clear()
        self.pbar_main.setValue(0)
        self.ml_performance_df = self.ml_performance_df.iloc[0:0]

        self.ml_timer.stop()
        self.ml_timer.start(100)

        selection_flags: list[bool] = []
        total = self.algorithm_list_widget.count()
        self.selected_algorithm_count = total
        for index in range(total):
            item = self.algorithm_list_widget.item(index)
            if index == 0 and item.checkState() == Qt.Checked:
                selection_flags = [True] * (total - 1)
                break
            if index == 0 and item.checkState() == Qt.Unchecked:
                continue
            selection_flags.append(item.checkState() == Qt.Checked)
        self.selected_algorithm_count = sum(selection_flags)

        if all(not flag for flag in selection_flags):
            self._set_pair_idle(self.btn_ml_start, self.btn_ml_stop)
            self._notify("No algorithms selected!", "warning")
            self.ml_timer.stop()
            return

        train_size = self.dsp_ml_split.value()
        random_state = self.spn_ml_seed.value()
        base_dir = self.get_base_dir()
        initial_points = self.spn_ml_init_points.value()
        iterations = self.spn_ml_iterations.value()
        cv_scheme = "Random"
        if self.cmb_ml_cv is not None:
            cv_scheme = self.cmb_ml_cv.currentText().strip() or "Random"
        self.ml_name_suffix = f"_{cv_scheme}_{train_size:g}_{random_state}"

        self.ml_thread_obj = WorkerThread(
            lambda: self._create_ml_process(
                train_size,
                random_state,
                base_dir,
                self.ml_message_queue,
                selection_flags,
                initial_points,
                iterations,
                random_state,
                cv_scheme,
            )
        )
        self.ml_thread_obj.results.connect(self.on_ml_training_started)
        self.ml_thread_obj.log.connect(self.on_ml_training_failed)
        self.ml_thread_obj.finished.connect(self.ml_thread_obj.deleteLater)
        self.ml_thread_obj.start()

    @staticmethod
    def _create_ml_process(
        train_size,
        random_state,
        base_dir,
        message_queue,
        selection_flags,
        initial_points,
        iterations,
        seed,
        cv_scheme,
    ) -> Process:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        data_candidates = [
            os.path.join(base_dir, "ml_inputs.csv"),
            os.path.join(os.path.dirname(base_dir), "ml_inputs.csv"),
            "ml_inputs.csv",
        ]
        data_path = next((path for path in data_candidates
                          if os.path.isfile(path)), data_candidates[1])
        if not os.path.isfile(data_path):
            raise FileNotFoundError(
                "ml_inputs.csv is missing - merge the datasets first")
        dataset = pd.read_csv(data_path)
        x = dataset.iloc[:, :-1]
        y = dataset.iloc[:, -1]

        exp_candidates = [
            os.path.join(base_dir, "exp_data.csv"),
            os.path.join(os.path.dirname(base_dir), "exp_data.csv"),
            "exp_data.csv",
        ]
        exp_path = next((path for path in exp_candidates
                         if os.path.isfile(path)), None)
        groups_train = {}
        if exp_path is not None:
            experiment = pd.read_csv(exp_path)
            if len(dataset) != len(experiment):
                raise ValueError(
                    "ml_inputs.csv and exp_data.csv are not row-aligned")
            groups = _cv_groups(experiment, x)
            split = train_test_split(
                x, y, groups["composition"], groups["pair"],
                groups["mol1"], groups["mol2"],
                train_size=train_size, shuffle=True, random_state=random_state,
            )
            groups_train = {
                "composition": np.asarray(split[4]),
                "pair": np.asarray(split[6]),
                "mol1": np.asarray(split[8]),
                "mol2": np.asarray(split[10]),
            }
        else:
            if cv_scheme != "Random":
                raise ValueError(
                    f"{cv_scheme} CV needs exp_data.csv; use Random instead")
            split = train_test_split(
                x, y, train_size=train_size, shuffle=True,
                random_state=random_state,
            )
        x_train, x_test, y_train, y_test = split[:4]
        suffix = f"_{cv_scheme}_{train_size:g}_{random_state}"
        process = Process(
            target=ml_worker,
            args=(
                base_dir, message_queue, x_train, x_test, y_train, y_test,
                selection_flags, initial_points, iterations, seed,
                cv_scheme, groups_train, f"{train_size:g}", suffix,
            ),
            daemon=True,
        )
        process.start()
        return process

    def on_ml_training_started(self, process_obj: Process) -> None:
        self.ml_process = process_obj
        self._set_pair_running(self.btn_ml_start, self.btn_ml_stop)
        self._notify("ML process is running...", "running")

    def on_ml_training_failed(self, message: str) -> None:
        self.ml_process = None
        self.selected_algorithm_count = 0
        self.ml_timer.stop()
        self._set_pair_idle(self.btn_ml_start, self.btn_ml_stop)
        self._notify(f"ML training failed: {message}", "error")
        self._guide_task_failed(f"ML training failed: {message}")

    def on_ml_queue_tick(self) -> None:
        while True:
            try:
                message = self.ml_message_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(message, pd.DataFrame):
                self.ml_performance_df = pd.concat(
                    [self.ml_performance_df, message], ignore_index=True, axis=0
                )
                metric = str(self.cmb_ml_metric.currentText().strip())
                ascending = metric in ("MSE", "MAE")
                self.ml_performance_df.sort_values(
                    by=metric, inplace=True, ascending=ascending, ignore_index=True
                )
                best_name = self.ml_performance_df["name"][0]
                self.txt_ml_optimal_model.setPlainText(
                    self.algorithm_display_names[best_name]
                )
                self.ml_optimal_model = self.algorithm_display_names[best_name]
                from ml_training import NAME_MAP
                self.ml_optimal_model_file = (
                    NAME_MAP.get(best_name, best_name) + self.ml_name_suffix
                )
                self.txt_ml_r2.setPlainText(f"{self.ml_performance_df['R2'][0]:.4f}")
                self.txt_ml_mse.setPlainText(f"{self.ml_performance_df['MSE'][0]:.4f}")
                self.txt_ml_mae.setPlainText(f"{self.ml_performance_df['MAE'][0]:.4f}")
                self.pbar_main.setValue(
                    self.ml_performance_df.shape[0] / self.selected_algorithm_count * 100
                )
                self._notify("ML process is running...", "running")
            else:
                html_log = ansi_to_html(str(message))
                cursor = self.txt_ml_log.textCursor()
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.insertHtml(html_log + "<br>")
                self.txt_ml_log.verticalScrollBar().setValue(
                    self.txt_ml_log.verticalScrollBar().maximum()
                )

        if self.ml_process is not None and not self.ml_process.is_alive():
            self.ml_process.join()
            if self.ml_process.exitcode != 0:
                print(f"Child process exited abnormally: exitcode={self.ml_process.exitcode}")
            self.ml_process = None
            self.selected_algorithm_count = 0
            self._notify("ML task completed.")
            self._finish_progress()
            self._guide_step_finished("ml")
            self.ml_timer.stop()
            self._set_pair_idle(self.btn_ml_start, self.btn_ml_stop)

    def stop_ml_training(self) -> None:
        self._set_button_state(
            self.btn_ml_stop,
            text="Stopping",
            callback=None,
            qss=self.STOP_BUTTON_QSS,
            enabled=False,
        )
        if self.ml_process and self.ml_process.is_alive():
            self.ml_process.terminate()
            self.ml_process.join()
            self.ml_process = None
            self.selected_algorithm_count = 0
            self.ml_timer.stop()
            self._notify("ML task stopped!")
        self._guide_task_stopped("ml", "ML training stopped by the user")
        self._set_pair_idle(self.btn_ml_start, self.btn_ml_stop)

    # ==================================================================
    # Deep-learning training
    # ==================================================================
    def start_dl_training(self) -> None:
        if self.dl_process and self.dl_process.is_alive():
            self._notify("DL process is already running!", "warning")
            return
        if not self.check_ml_inputs("train DL models"):
            return
        if self.spn_dl_epochs.value() == 0:
            self._set_pair_idle(self.btn_dl_start, self.btn_dl_stop)
            self._notify("Epochs cannot be 0!", "warning")
            self.dl_timer.stop()
            return

        self._set_pair_loading(self.btn_dl_start, self.btn_dl_stop)
        self._notify("DL process has been started and is now executing...", "running")
        self.txt_dl_log.clear()
        self.pbar_main.setValue(0)
        self.dl_performance_df = self.dl_performance_df.iloc[0:0]

        self.dl_timer.stop()
        self.dl_timer.start(100)

        train_size = self.dsp_dl_split.value()
        random_state = self.spn_dl_seed.value()
        epochs = self.spn_dl_epochs.value()
        early_stopping = self.spn_dl_early_stop.value()
        device = self.cmb_dl_device.currentText()
        batch_size = self.spn_dl_batch.value()
        learning_rate = self.dsp_dl_learning_rate.value()
        dropout = self.dsp_dl_dropout.value()
        base_dir = self.get_base_dir()

        self.dl_thread_obj = WorkerThread(
            lambda: self._create_dl_process(
                train_size, random_state, epochs, early_stopping, device,
                batch_size, learning_rate, dropout, base_dir,
                self.dl_message_queue,
            )
        )
        self.dl_thread_obj.results.connect(self.on_dl_training_started)
        self.dl_thread_obj.log.connect(self.on_dl_training_failed)
        self.dl_thread_obj.finished.connect(self.dl_thread_obj.deleteLater)
        self.dl_thread_obj.start()

    @staticmethod
    def _create_dl_process(
        train_size,
        random_state,
        epochs,
        early_stopping,
        device,
        batch_size,
        learning_rate,
        dropout,
        base_dir,
        message_queue,
    ) -> Process:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        dataset = pd.read_csv("dl_inputs.csv")
        x = dataset.iloc[:, :-1]
        y = dataset.iloc[:, -1]

        std_feats = StandardScaler()
        std_krfps = StandardScaler()
        x_feats = x.iloc[:, :35]
        x_krfps = x.iloc[:, 35:]
        x_feats_scaled = std_feats.fit_transform(x_feats)
        x_krfps_scaled = std_krfps.fit_transform(x_krfps)
        x = pd.concat(
            [
                pd.DataFrame(x_feats_scaled, columns=x.columns[:35]),
                pd.DataFrame(x_krfps_scaled, columns=x.columns[35:]),
            ],
            axis=1,
        )

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, train_size=train_size, shuffle=True, random_state=random_state
        )
        process = Process(
            target=dl_worker,
            args=(
                base_dir, message_queue, x_train, x_test, y_train, y_test,
                epochs, early_stopping, device, batch_size, learning_rate,
                dropout, random_state,
            ),
            daemon=True,
        )
        process.start()
        return process

    def on_dl_training_started(self, process_obj: Process) -> None:
        self.dl_process = process_obj
        self._set_pair_running(self.btn_dl_start, self.btn_dl_stop)
        self._notify("DL process is running...", "running")

    def on_dl_training_failed(self, message: str) -> None:
        self.dl_process = None
        self.dl_timer.stop()
        self._set_pair_idle(self.btn_dl_start, self.btn_dl_stop)
        self._notify(f"DL failed to start: {message}", "error")
        self._guide_task_failed(f"DL training failed: {message}")

    def on_dl_queue_tick(self) -> None:
        """Drain the ACIN message queue and refresh the loss monitor."""
        while True:
            try:
                message = self.dl_message_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(message, pd.DataFrame):
                self.dl_performance_df = pd.concat(
                    [self.dl_performance_df, message], ignore_index=True, axis=0
                )
                self.dl_performance_df.sort_values(
                    by="Loss", inplace=True, ascending=True, ignore_index=True
                )
                self.txt_dl_r2.setPlainText(f"{self.dl_performance_df['R2'][0]:.4f}")
                self.txt_dl_mse.setPlainText(f"{self.dl_performance_df['MSE'][0]:.4f}")
                self.txt_dl_mae.setPlainText(f"{self.dl_performance_df['MAE'][0]:.4f}")
                self.txt_dl_loss.setPlainText(f"{self.dl_performance_df['Loss'][0]:.4f}")
            elif isinstance(message, int):
                self.pbar_main.setValue(message / self.spn_dl_epochs.value() * 100)
                self._notify("DL process is running...", "running")
            elif isinstance(message, str):
                if message.lower().startswith(self.MSG_PREFIX_END):
                    self.pbar_main.setValue(100)
                    self._notify("DL task completed.")
                    self._finish_progress()
                    self._guide_step_finished("dl")
                else:
                    html_log = ansi_to_html(str(message))
                    cursor = self.txt_dl_log.textCursor()
                    cursor.movePosition(QTextCursor.MoveOperation.End)
                    cursor.insertHtml(html_log + "<br>")
                    self.txt_dl_log.verticalScrollBar().setValue(
                        self.txt_dl_log.verticalScrollBar().maximum()
                    )

        if self.dl_process is not None and not self.dl_process.is_alive():
            self.dl_process.join()
            if self.dl_process.exitcode != 0:
                print(f"Child process exited abnormally: exitcode={self.dl_process.exitcode}")
            self.dl_process = None
            self._notify("DL task completed.")
            self._finish_progress()
            self._guide_step_finished("dl")
            self.dl_timer.stop()
            self._set_pair_idle(self.btn_dl_start, self.btn_dl_stop)

    def stop_dl_training(self) -> None:
        self._set_button_state(
            self.btn_dl_stop,
            text="Stopping",
            callback=None,
            qss=self.STOP_BUTTON_QSS,
            enabled=False,
        )
        if self.dl_process and self.dl_process.is_alive():
            self.dl_process.terminate()
            self.dl_process.join()
            self.dl_process = None
            self.dl_timer.stop()
            self._notify("DL task stopped!")
        self._guide_task_stopped("dl", "DL training stopped by the user")
        self._set_pair_idle(self.btn_dl_start, self.btn_dl_stop)

    # ==================================================================
    # Substructure ranking
    # ==================================================================
    def load_acin_substructure_weights(self) -> Optional[pd.DataFrame]:
        try:
            path = os.path.join(self.get_base_dir(), "acin_weights.csv")
            df = pd.read_csv(path).set_index("krfp_idx")
        except FileNotFoundError:
            self._notify("Warning: acin_weights.csv not found — please run DL training first.", "warning")
            return None
        except Exception as exc:
            self._notify(f"Warning: failed to read acin_weights.csv — {exc}", "warning")
            return None
        self.acin_substructure_weights = df
        return df

    def start_ranking(self) -> None:
        self.rank_stop_event.clear()
        self.ranking_scene.clear()
        self.gvw_rank_substructures.setVisible(True)
        placeholder = getattr(self, "rank_placeholder", None)
        if placeholder is not None:
            placeholder.hide()

        if not self.ensure_spectrum_canvas():
            return

        self._notify("Ranking...", "running")
        self._set_task_running(self.btn_rank_run, self.stop_ranking, running_text=None)

        top_k = self.spn_rank_top_k.value()
        substructure_dir = os.path.join(self.plots_dir, "substructures")
        weights_path = os.path.join(self.get_base_dir(), "acin_weights.csv")
        self._last_ranking_error = ""
        self.rank_thread_obj = WorkerThread(
            lambda: self._create_rank_process(
                top_k, substructure_dir, self.rank_stop_event, weights_path
            )
        )
        self.rank_thread_obj.results.connect(self.on_ranking_finished)
        self.rank_thread_obj.error.connect(self._remember_ranking_error)
        self.rank_thread_obj.finished.connect(self.rank_thread_obj.deleteLater)
        self.rank_thread_obj.start()

    @staticmethod
    def _create_rank_process(top_k: int, substructure_dir: str,
                             stop_event: Event, weights_path: str = None):
        return run_pool_with_stop(
            rank_worker,
            args=(top_k, substructure_dir, True, True),
            kwds={"weights_path": weights_path},
            stop_event=stop_event,
        )

    def stop_ranking(self) -> None:
        self.rank_stop_event.set()
        self._set_button_state(
            self.btn_rank_run,
            text=None,
            callback=None,
            qss=self.STOP_BUTTON_QSS,
            enabled=False,
        )
        self._notify("Stopping ranking...")

    def _remember_ranking_error(self, message: str) -> None:
        self._last_ranking_error = message

    def on_ranking_finished(self, result) -> None:
        if result == -1:
            self.rank_stop_event.clear()
            self._notify("Ranking stopped!")
            self._guide_task_stopped("ranking", "Ranking stopped by the user")
            self._set_task_idle(self.btn_rank_run, self.start_ranking, idle_text=None)
            return

        n_col = 6
        size = 145
        spacing = 8.5
        files = sorted(
            os.listdir(result),
            key=lambda x: int(os.path.splitext(x)[0]) if x.split(".")[0].isdigit() else 1 << 30,
        )
        for index, filename in enumerate(files):
            row = index // n_col
            col = index % n_col
            original = QPixmap(os.path.join(result, filename))
            if original.isNull():
                print(f"Failed to load: {os.path.join(result, filename)}")
                continue
            x = col * (size + spacing)
            y = row * (size + spacing)
            thumbnail = self.get_thumbnail(original, QSize(size, size))
            item = ClickablePixmapItem(original, thumbnail, callback=self.on_thumbnail_clicked)
            item.setPos(x, y)
            self.ranking_scene.addItem(item)
        self._notify("Ranking completed.")
        self._finish_progress()
        self._guide_step_finished("ranking")
        self._set_task_idle(self.btn_rank_run, self.start_ranking, idle_text=None)

    def reset_spectrum_content(self) -> None:
        if self.spectrum_plotter is not None:
            try:
                plotter = self.spectrum_plotter
                figure = getattr(plotter, "_fig", None)
                canvas = figure.canvas if figure is not None else None
                if canvas is not None:
                    for attr in (
                        "_cid_move", "_cid_scroll", "_cid_press",
                        "_cid_release", "_cid_dblclick", "_cid_draw",
                    ):
                        cid = getattr(plotter, attr, None)
                        if cid is not None:
                            try:
                                canvas.mpl_disconnect(cid)
                            except Exception:
                                pass
                            setattr(plotter, attr, None)
            except Exception:
                pass
            self.spectrum_plotter = None

        if self.spectrum_canvas is not None:
            try:
                self.spectrum_canvas.setParent(None)
                self.spectrum_canvas.deleteLater()
            except Exception:
                pass
            self.spectrum_canvas = None
        self.spectrum_fig = None

    def ensure_spectrum_canvas(self) -> bool:
        from acin_spectrum import ACINSpectrumBar

        if self.load_acin_substructure_weights() is None:
            return False
        if self.spectrum_frame is not None:
            self.reset_spectrum_content()

        self.spectrum_fig = Figure(figsize=(10, 1.7), facecolor="none")
        self.spectrum_canvas = FigureCanvasQTAgg(self.spectrum_fig)
        self.spectrum_canvas.setAttribute(Qt.WA_TranslucentBackground, True)
        self.spectrum_canvas.setStyleSheet("background: transparent;")
        self.spectrum_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spectrum_canvas.setMinimumHeight(180)

        if self.spectrum_frame is None:
            if self.gvw_rank_spectrum is None:
                self._notify("Warning: spectrum view has already been replaced.", "warning")
                return False
            old_view = self.gvw_rank_spectrum
            parent_widget = old_view.parentWidget()

            self.spectrum_frame = QFrame(parent_widget)
            self.spectrum_frame.setObjectName("spectrumFrame")
            self.spectrum_frame.setAttribute(Qt.WA_StyledBackground, True)
            self.spectrum_frame.setStyleSheet(
                "QFrame#spectrumFrame { background-color: #FFFFFF; "
                "border: 1px solid transparent; "
                "border-top-left-radius: 0px; border-top-right-radius: 0px; "
                "border-bottom-right-radius: 18px; border-bottom-left-radius: 18px; }"
            )
            frame_layout = QVBoxLayout(self.spectrum_frame)
            frame_layout.setContentsMargins(0, 0, 0, 0)
            frame_layout.setSpacing(0)
            frame_layout.addWidget(self.spectrum_canvas)

            if parent_widget is not None and parent_widget.layout() is not None:
                parent_widget.layout().replaceWidget(old_view, self.spectrum_frame)
            else:
                self.spectrum_frame.setGeometry(old_view.geometry())
                self.spectrum_frame.show()
            old_view.deleteLater()

            self.spectrum_frame.setSizePolicy(old_view.sizePolicy())
            self.spectrum_frame.setFocusPolicy(Qt.StrongFocus)
            self.gvw_rank_spectrum = None
        else:
            frame_layout = self.spectrum_frame.layout()
            if frame_layout is not None:
                frame_layout.addWidget(self.spectrum_canvas)
            else:
                self.spectrum_canvas.setParent(self.spectrum_frame)
                self.spectrum_canvas.show()

        try:
            self.spectrum_plotter = ACINSpectrumBar(
                csv_path=self.acin_substructure_weights,
                out_path=None,
                show_plot=False,
                fig=self.spectrum_fig,
                USE_BLIT=True,
                FONT_SCALE=0.1,
                FONT_WEIGHT="normal",
                TITLE_FONT_WEIGHT="normal",
                XLABEL_FONT_WEIGHT="normal",
                SUBPLOT_ADJUST={"left": 0.01, "right": 0.98, "top": 0.93, "bottom": 0.14},
                TRANSPARENT_BG=True,
                BG_COLOR=None,
                AXES_BG_COLOR=None,
                CBAR_BG_COLOR=None,
                AX_SPINE_LW=0.3,
                CB_OUTLINE_LW=0.3,
                AX_TICK_WIDTH=0.3,
                CB_TICK_WIDTH=0.3,
                CB_TICK_PAD=4,
                TITLE_TEXT="",
                XLABEL_TEXT="Substructure index",
                XLABEL_PAD=0,
                AX_TICK_PAD=3,
                CBAR_LABEL="Weight",
                CBAR_LABEL_PAD=-3,
                SHOW_XTICKLABELS=True,
                AX_NBINS=6,
                CB_FRACTION=0.025,
                CB_ASPECT=10,
                HOVER_THEME="dark",
                HOVER_FONT_WEIGHT="normal",
                HOVER_TEXT_FORMAT="line",
                HOVER_OFFSET=(5, 5),
                HOVER_FONTSIZE=8,
                HOVER_VLINE_STYLE="--",
                HOVER_VLINE_LW=0.2,
                HOVER_VLINE_ALPHA=0.5,
            )
            idx, weight = self.spectrum_plotter.load_weights()
            self.spectrum_plotter.plot_bar(idx, weight)
        except Exception as exc:
            traceback.print_exc()
            self.status_signal.emit('A background task failed. See the state log for details.', 'error')
            self._notify(f"Warning: failed to plot spectrum — {exc}", "warning")
            if self.spectrum_canvas is not None:
                try:
                    self.spectrum_canvas.setParent(None)
                    self.spectrum_canvas.deleteLater()
                except Exception:
                    pass
            self.spectrum_canvas = None
            self.spectrum_plotter = None
            self.spectrum_fig = None
            return False

        self.spectrum_canvas.draw()
        return True

    # ==================================================================
    # SHAP evaluation
    # ==================================================================
    def start_analysis(self) -> None:
        self.analysis_stop_event.clear()
        self.beeswarm_scene.clear()
        self.dependency_scene.clear()

        analysis_model = self.cmb_eval_shap_model.currentText()
        if not analysis_model:
            self._set_task_idle(self.btn_eval_analyse, self.start_analysis, idle_text="ANALYSE")
            self._notify("Please select a SHAP model in the dropdown first!", "warning")
            return
        if not self.check_ml_inputs("run model analysis"):
            return

        self._notify("Analysing...", "running")
        self._set_task_running(self.btn_eval_analyse, self.stop_analysis)

        models_path = os.path.join(self.get_base_dir(), "ml_models")
        if analysis_model.lower() == "optimal":
            analysis_model = (self.ml_optimal_model_file
                              or self.ml_optimal_model)
        analysis_meta = _model_meta(models_path, analysis_model)
        train_size = (float(analysis_meta["split"]) if analysis_meta
                      else self.dsp_ml_split.value())
        random_state = (int(analysis_meta["seed"]) if analysis_meta
                        else self.spn_ml_seed.value())
        fitting_model = self.btn_group_eval_fitting_type.checkedButton().text().lower()
        base_dir = self.plots_dir

        self._last_analysis_error = ""
        self.analysis_thread_obj = WorkerThread(
            lambda: self._create_analysis_process(
                models_path,
                train_size,
                random_state,
                analysis_model,
                fitting_model,
                base_dir,
                self.analysis_stop_event,
            )
        )
        self.analysis_thread_obj.results.connect(self.on_analysis_finished)
        self.analysis_thread_obj.error.connect(self._remember_analysis_error)
        self.analysis_thread_obj.finished.connect(self.analysis_thread_obj.deleteLater)
        self.analysis_thread_obj.start()

    @staticmethod
    def _create_analysis_process(
        models_path,
        train_size,
        random_state,
        analysis_model,
        fitting_model,
        base_dir,
        stop_event,
    ):
        return run_pool_with_stop(
            analyse_worker,
            args=(models_path, train_size, random_state, analysis_model, fitting_model),
            kwds={"dpi_beeswarm": 500, "dpi_deps": 300, "base_dir": base_dir},
            stop_event=stop_event,
        )

    def stop_analysis(self) -> None:
        self.analysis_stop_event.set()
        self._set_button_state(
            self.btn_eval_analyse,
            text="Stopping",
            callback=None,
            qss=self.STOP_BUTTON_QSS,
            enabled=False,
        )
        self._notify("Stopping analysis...")

    def _remember_analysis_error(self, message: str) -> None:
        self._last_analysis_error = message

    def on_analysis_finished(self, result) -> None:
        if result == -1:
            self.analysis_stop_event.clear()
            self._notify("Analysis stopped!")
            self._guide_task_stopped("shap", "SHAP analysis stopped by the user")
            self._set_task_idle(self.btn_eval_analyse, self.start_analysis, idle_text="ANALYSE")
            return

        self.shap_beeswarm_img_path = result["path"]
        self.shap_dependency_img_dir = result["dir"]
        self.shap_descriptor_values_df = result["shap_values"]

        self._notify("Analysis completed.")
        self._finish_progress()
        self._guide_step_finished("analysis")
        self._set_task_idle(self.btn_eval_analyse, self.start_analysis, idle_text="ANALYSE")

        original = QPixmap(self.shap_beeswarm_img_path)
        thumbnail = self.get_thumbnail(
            original, self.gvw_eval_beeswarm.viewport().size()
        )
        item = ClickablePixmapItem(original, thumbnail, callback=self.on_thumbnail_clicked)
        self.beeswarm_scene.addItem(item)

        dependency_paths = [
            os.path.join(self.shap_dependency_img_dir, name)
            for name in os.listdir(self.shap_dependency_img_dir)
        ]
        n_col = 2
        size = 250
        spacing_col = 20
        spacing_row = -20
        for index, path in enumerate(dependency_paths):
            row = index // n_col
            col = index % n_col
            original = QPixmap(path)
            x = col * (size + spacing_col)
            y = row * (size + spacing_row)
            thumbnail = self.get_thumbnail(original, QSize(size, size))
            item = ClickablePixmapItem(original, thumbnail, callback=self.on_thumbnail_clicked)
            item.setPos(x, y)
            self.dependency_scene.addItem(item)

    # ==================================================================
    # Mixture-property prediction
    # ==================================================================
    def on_sam_smiles_changed(self) -> None:
        smiles_1 = self.txt_pred_sam_1.toPlainText().strip()
        smiles_2 = self.txt_pred_sam_2.toPlainText().strip()
        if smiles_1 == smiles_2:
            self.dsp_pred_ratio.setEnabled(False)
            self.dsp_pred_ratio.setValue(1.0)
        else:
            self.dsp_pred_ratio.setEnabled(True)

    def start_prediction(self) -> None:
        self.prediction_stop_event.clear()
        self.waterfall_scene.clear()
        self.clear_layout(self.lay_pred_mol_display)
        self.canvas_sam_1 = None
        self.canvas_sam_2 = None

        pred_model_sel = self.cmb_pred_shap_model.currentText()
        if not pred_model_sel:
            self._set_task_idle(self.btn_pred_run, self.start_prediction, idle_text="PREDICT")
            self._notify("Please select a SHAP model in the dropdown first!", "warning")
            return
        if not self.check_ml_inputs("run prediction"):
            return

        smiles_sam_1 = self.txt_pred_sam_1.toPlainText().strip()
        smiles_sam_2 = self.txt_pred_sam_2.toPlainText().strip()
        ok_1, err_1 = self.is_valid_smiles(smiles_sam_1)
        ok_2, err_2 = self.is_valid_smiles(smiles_sam_2)
        if not ok_1 or not ok_2:
            self._set_task_idle(self.btn_pred_run, self.start_prediction, idle_text="PREDICT")
            messages = []
            if not ok_1:
                messages.append(f"SAM-1: {err_1}")
            if not ok_2:
                messages.append(f"SAM-2: {err_2}")
            self._notify("Invalid SMILES — " + "; ".join(messages), "warning")
            return

        metadata = self._load_smiles_metadata()
        missing: list[str] = []
        if smiles_sam_1 and smiles_sam_1 not in metadata:
            missing.append(smiles_sam_1)
        if smiles_sam_2 and smiles_sam_2 != smiles_sam_1 and smiles_sam_2 not in metadata:
            missing.append(smiles_sam_2)
        if missing:
            filled, append_flag = self.prompt_missing_smiles_metadata(missing)
            if filled is None:
                self._notify("Prediction cancelled: SMILES metadata not provided.", "warning")
                return
            metadata.update(filled)
            if append_flag:
                rows = [
                    [
                        smiles,
                        metadata[smiles]["Symmetric"],
                        metadata[smiles]["Chain_length"],
                        metadata[smiles]["HeteroEndFrag"],
                    ]
                    for smiles in filled
                ]
                try:
                    self._append_smiles_metadata_csv(rows)
                except Exception as exc:
                    self._notify(f"Failed to append to SMILES.csv: {exc}", "warning")

        if smiles_sam_1 in metadata:
            m1 = metadata[smiles_sam_1]
            symmetric_1 = m1["Symmetric"]
            hetero_end_frag_1 = m1["HeteroEndFrag"]
            alkyl_chain_length_1 = m1["Chain_length"]
        else:
            symmetric_1, hetero_end_frag_1, alkyl_chain_length_1 = 0, 0, 1

        if smiles_sam_2 in metadata:
            m2 = metadata[smiles_sam_2]
            symmetric_2 = m2["Symmetric"]
            hetero_end_frag_2 = m2["HeteroEndFrag"]
            alkyl_chain_length_2 = m2["Chain_length"]
        else:
            symmetric_2, hetero_end_frag_2, alkyl_chain_length_2 = 0, 0, 1

        mol_prop_csv_path = os.path.join(self.mol_calc_dir, "mol_prop.csv")
        if not os.path.isfile(mol_prop_csv_path):
            self._notify(f"mol_prop.csv not found at: {mol_prop_csv_path}", "error")
            return
        try:
            mol_prop_df = pd.read_csv(mol_prop_csv_path)
        except Exception as exc:
            self._notify(f"Failed to read mol_prop.csv: {exc}", "error")
            return

        property_smiles = set(mol_prop_df["SMILES"].astype(str).str.strip())
        missing_property: list[tuple[str, str]] = []
        if smiles_sam_1 not in property_smiles:
            missing_property.append(("SAM-1", smiles_sam_1))
        if smiles_sam_2 not in property_smiles:
            missing_property.append(("SAM-2", smiles_sam_2))
        if missing_property:
            details_html = (
                "<div style='font-family: Consolas, monospace; font-size: 12px; "
                "color: #a8d0ff; background-color: #1e2a44; padding: 8px; "
                "border-radius: 6px;'>"
            )
            for tag, smiles in missing_property:
                chunks = [smiles[i:i + 50] for i in range(0, len(smiles), 50)]
                smiles_display = "<br>&nbsp;&nbsp;&nbsp;&nbsp;".join(chunks)
                details_html += (
                    f"<b style='color:#e8eef8;'>{tag}:</b>"
                    f"<br>&nbsp;&nbsp;&nbsp;&nbsp;{smiles_display}<br><br>"
                )
            details_html += "</div>"
            self._show_info_dialog(
                "Missing Properties",
                "<div style=\"font-family: 'Consolas'; font-size: 13px; "
                "color: #b8c2d6; line-height: 1.5;\">"
                "The following SMILES are not in <b style='color:#e8eef8;'>mol_prop.csv</b>.<br>"
                "Please run <i>Molecular Calculation</i> for them first:"
                "</div>",
                window_title="SMILES not in mol_prop.csv",
                details_html=details_html,
                buttons=("Ok",),
                min_width=520,
            )
            self._notify("Prediction aborted: some SMILES have no computed properties.", "warning")
            return

        self._notify("Prediction is running...", "running")
        self._set_task_running(self.btn_pred_run, self.stop_prediction)
        self.txt_pred_sam_1.setEnabled(False)
        self.txt_pred_sam_2.setEnabled(False)

        mixture = 0 if smiles_sam_1 == smiles_sam_2 else 1
        bandgap = self.dsp_pred_bandgap.value()
        additive = (
            1
            if self.cmb_pred_additive.currentText().strip().lower() == "true"
            else 0
        )
        ratio = self.dsp_pred_ratio.value()
        self._prediction_ratio = ratio
        self._prediction_inputs = (smiles_sam_1, smiles_sam_2)

        smiles_dir = {"SMILES": [], "Symmetric": [], "Chain_length": [], "HeteroEndFrag": []}
        experiment_condition = {
            "SAM_1": [], "SAM_2": [], "SAMs_ratio": [],
            "Bandgap": [], "Mixture": [], "MACl_additive": [],
        }
        smiles_dir["SMILES"].extend([smiles_sam_1, smiles_sam_2])
        smiles_dir["Symmetric"].extend([symmetric_1, symmetric_2])
        smiles_dir["Chain_length"].extend([alkyl_chain_length_1, alkyl_chain_length_2])
        smiles_dir["HeteroEndFrag"].extend([hetero_end_frag_1, hetero_end_frag_2])
        experiment_condition["SAM_1"].append(smiles_sam_1)
        experiment_condition["SAM_2"].append(smiles_sam_2)
        experiment_condition["SAMs_ratio"].append(ratio)
        experiment_condition["Bandgap"].append(bandgap)
        experiment_condition["Mixture"].append(mixture)
        experiment_condition["MACl_additive"].append(additive)

        smiles_df = pd.DataFrame.from_dict(smiles_dir)
        exp_cond_df = pd.DataFrame.from_dict(experiment_condition)
        from mol_calc import MolCalc

        data, _ = MolCalc.transform(
            experiment_condition=exp_cond_df,
            smiles=smiles_df,
            mol_prop=mol_prop_df,
        )

        models_path = os.path.join(self.get_base_dir(), "ml_models")
        prediction_meta = _model_meta(models_path, pred_model_sel)
        train_size = (float(prediction_meta["split"]) if prediction_meta
                      else self.dsp_ml_split.value())
        random_state = (int(prediction_meta["seed"]) if prediction_meta
                        else self.spn_ml_seed.value())
        base_dir = self.plots_dir

        self.prediction_thread_obj = WorkerThread(
            lambda: self._create_predict_process(
                models_path,
                train_size,
                random_state,
                pred_model_sel,
                data,
                base_dir,
                self.prediction_stop_event,
            )
        )
        self.prediction_thread_obj.results.connect(self.on_prediction_finished)
        self.prediction_thread_obj.log.connect(self.on_prediction_failed)
        self.prediction_thread_obj.finished.connect(self.on_prediction_thread_done)
        self.prediction_thread_obj.finished.connect(self.prediction_thread_obj.deleteLater)
        self.prediction_thread_obj.finished.connect(
            lambda: (
                self.txt_pred_sam_1.setEnabled(True),
                self.txt_pred_sam_2.setEnabled(True),
            )
        )
        self.prediction_thread_obj.start()

    @staticmethod
    def _create_predict_process(
        models_path,
        train_size,
        random_state,
        pred_model_sel,
        data,
        base_dir,
        stop_event,
    ):
        return run_pool_with_stop(
            predict_worker,
            args=(models_path, train_size, random_state, pred_model_sel, data, base_dir),
            stop_event=stop_event,
        )

    def stop_prediction(self) -> None:
        self.prediction_stop_event.set()
        self._set_button_state(
            self.btn_pred_run,
            text="Stopping",
            callback=None,
            qss=self.STOP_BUTTON_QSS,
            enabled=False,
        )
        self._notify("Stopping prediction...")

    def on_prediction_failed(self, message: str) -> None:
        self._notify(f"Prediction failed: {message}", "error")
        self._set_task_idle(self.btn_pred_run, self.start_prediction, idle_text="PREDICT")

    def on_prediction_thread_done(self) -> None:
        if not self.btn_pred_run.isEnabled() or self.btn_pred_run.text() != "PREDICT":
            self._set_task_idle(self.btn_pred_run, self.start_prediction,
                                idle_text="PREDICT")

    def on_prediction_finished(self, result) -> None:
        try:
            if result == -1:
                self.prediction_stop_event.clear()
                self._notify("Prediction stopped!")
                self._set_task_idle(self.btn_pred_run, self.start_prediction, idle_text="PREDICT")
                return

            original = QPixmap(result["path"])
            thumbnail = self.get_thumbnail(
                original, self.gvw_pred_waterfall.viewport().size()
            )
            item = ClickablePixmapItem(original, thumbnail, callback=self.on_thumbnail_clicked)
            self.waterfall_scene.addItem(item)

            smiles_sam_1, smiles_sam_2 = getattr(
                self, "_prediction_inputs",
                (self.txt_pred_sam_1.toPlainText().strip(),
                 self.txt_pred_sam_2.toPlainText().strip()))
            ratio = getattr(self, "_prediction_ratio", None)

            pure_smiles, pure_title = None, ""
            if smiles_sam_1 == smiles_sam_2:
                pure_smiles, pure_title = smiles_sam_1, "Single-component SAM"
            elif ratio is not None and ratio >= 1.0:
                pure_smiles, pure_title = smiles_sam_1, "SAM-1"
            elif ratio is not None and ratio <= 0.0:
                pure_smiles, pure_title = smiles_sam_2, "SAM-2"

            def _fit_canvas(canvas) -> None:
                canvas.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
                canvas.setMinimumHeight(120)

            def _add_molecule(canvas, caption: str, stretch: int) -> None:
                holder = QWidget()
                holder.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
                holder.setMinimumHeight(140)
                column = QVBoxLayout(holder)
                column.setContentsMargins(0, 0, 0, 0)
                column.setSpacing(2)
                title = QLabel(caption)
                title.setAlignment(Qt.AlignmentFlag.AlignCenter)
                title.setFixedHeight(20)
                title.setStyleSheet(
                    "QLabel { color: #dbe4f0; font-size: 12px; }")
                column.addWidget(title)
                column.addWidget(canvas, 1)
                self.lay_pred_mol_display.addWidget(holder, stretch)

            if pure_smiles is not None:
                self.canvas_sam_1 = Molecule3DCanvas(
                    pure_smiles,
                    n_frames=180,
                    fps=30,
                    title="",
                )
                _fit_canvas(self.canvas_sam_1)
                self.lay_pred_mol_display.addStretch(1)
                _add_molecule(self.canvas_sam_1, pure_title, 2)
                self.lay_pred_mol_display.addStretch(1)
            else:
                self.canvas_sam_1 = Molecule3DCanvas(
                    smiles_sam_1, n_frames=180, fps=30, title=""
                )
                self.canvas_sam_2 = Molecule3DCanvas(
                    smiles_sam_2, n_frames=180, fps=30, title=""
                )
                _fit_canvas(self.canvas_sam_1)
                _fit_canvas(self.canvas_sam_2)
                _add_molecule(self.canvas_sam_1, "SAM-1", 1)
                _add_molecule(self.canvas_sam_2, "SAM-2", 1)

            self._notify("Prediction completed.")
            self._finish_progress()
            self._set_task_idle(self.btn_pred_run, self.start_prediction, idle_text="PREDICT")
        finally:
            self.txt_pred_sam_1.setEnabled(True)
            self.txt_pred_sam_2.setEnabled(True)

    # ==================================================================
    # Thumbnail helpers
    # ==================================================================
    def on_thumbnail_clicked(self, item: ClickablePixmapItem) -> None:
        pixmap = item.original
        dialog = QDialog(self)
        dialog.resize(800, 800)
        dialog.setStyleSheet(self.DIALOG_QSS)
        layout = QVBoxLayout(dialog)
        scene = QGraphicsScene()
        pixmap_item = scene.addPixmap(pixmap)
        scene.setSceneRect(pixmap_item.boundingRect())
        view = QGraphicsView(scene)
        view.setStyleSheet("QGraphicsView { background-color: #1e2a44; border: none; }")
        view.setDragMode(QGraphicsView.ScrollHandDrag)

        def wheelEvent(event) -> None:  # noqa: N802
            factor = 1.1 if event.angleDelta().y() >= 0 else 0.9
            view.scale(factor, factor)
            event.accept()

        view.wheelEvent = wheelEvent
        layout.addWidget(view)
        dialog.exec()

    def get_thumbnail(self, original: QPixmap, target_size: QSize, padding: int = 5) -> QPixmap:
        dpr = self.devicePixelRatioF()
        padding_physical = int(padding * dpr)
        physical = QSize(
            int(target_size.width() * dpr - 2 * padding_physical),
            int(target_size.height() * dpr - 2 * padding_physical),
        )
        thumbnail = original.scaled(physical, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        thumbnail.setDevicePixelRatio(dpr)
        return thumbnail

    def clear_layout(self, layout) -> None:
        while layout.count() > 0:
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                if isinstance(widget, Molecule3DCanvas):
                    try:
                        widget.stop_animation()
                    except Exception:
                        pass
                widget.setParent(None)
                widget.deleteLater()
            elif item.layout() is not None:
                self.clear_layout(item.layout())

    # ==================================================================
    # Cache management
    # ==================================================================
    def clear_cache(self) -> None:
        base_dir = self.get_base_dir()
        items = [
            ("ml_models", True, "Trained ML models           (ml_models/)"),
            ("dl_models", True, "Trained DL models           (dl_models/)"),
            ("shap_values", True, "SHAP value cache            (plots/shap_values/)"),
            (
                "plots_other",
                True,
                "Other plot outputs          (plots/beeswarm, dependencies, waterfall, substructures...)",
            ),
            ("temp", True, "Temporary files             (temp/)"),
            (
                "acin_weights",
                False,
                "ACIN weights                (acin_weights.csv)",
            ),
        ]

        dialog = QDialog(self)
        dialog.setWindowTitle("Clear Cache")
        dialog.setMinimumWidth(660)
        dialog.setStyleSheet(self.DIALOG_QSS)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        icon_label = QLabel()
        icon_label.setFixedSize(24, 24)
        icon_label.setPixmap(
            self.style().standardIcon(QStyle.SP_MessageBoxWarning).pixmap(24, 24)
        )
        header.addWidget(icon_label, 0, Qt.AlignVCenter)
        title_label = QLabel("Clear Cache")
        title_label.setStyleSheet(
            "font-family: 'Consolas'; font-size: 15px; font-weight: bold; color: #e8eef8;"
        )
        header.addWidget(title_label, 1, Qt.AlignVCenter)
        layout.addLayout(header)

        body_label = QLabel(
            "<div style=\"font-family: 'Consolas'; font-size: 13px; color: #b8c2d6;\">"
            "Select the caches you want to permanently delete:"
            "</div>"
        )
        body_label.setTextFormat(Qt.RichText)
        body_label.setWordWrap(True)
        layout.addWidget(body_label)

        toggle_row = QHBoxLayout()
        toggle_row.setContentsMargins(0, 0, 0, 0)
        toggle_row.setSpacing(8)
        select_all_button = make_dialog_button("Select All")
        deselect_all_button = make_dialog_button("Deselect All")
        toggle_row.addWidget(select_all_button)
        toggle_row.addWidget(deselect_all_button)
        toggle_row.addStretch(1)
        layout.addLayout(toggle_row)

        checkboxes: dict[str, QCheckBox] = {}
        for key, default, label in items:
            checkbox = QCheckBox(label)
            checkbox.setChecked(default)
            checkbox.setStyleSheet(
                "QCheckBox { color: #dcdfe4; font-family: 'Consolas'; "
                "font-size: 13px; spacing: 8px; }"
            )
            checkboxes[key] = checkbox
            layout.addWidget(checkbox)

        def set_all(state: bool) -> None:
            for checkbox in checkboxes.values():
                checkbox.setChecked(state)

        select_all_button.clicked.connect(lambda: set_all(True))
        deselect_all_button.clicked.connect(lambda: set_all(False))

        layout.addSpacing(4)
        warn_label = QLabel(
            "<div style=\"font-family: 'Consolas'; font-size: 13px; "
            "color: #f0a0a0; font-weight: bold;\">"
            "This action cannot be undone.</div>"
        )
        warn_label.setTextFormat(Qt.RichText)
        layout.addWidget(warn_label)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        cancel_button = make_dialog_button("Cancel")
        clear_button = make_dialog_button("Clear Selected", default=True)
        cancel_button.clicked.connect(dialog.reject)
        clear_button.clicked.connect(dialog.accept)
        button_row.addWidget(cancel_button)
        button_row.addWidget(clear_button)
        layout.addLayout(button_row)

        if dialog.exec() != QDialog.Accepted:
            return

        selected = [key for key, checkbox in checkboxes.items() if checkbox.isChecked()]
        if not selected:
            self._notify("No cache selected.", "warning")
            return

        if "ml_models" in selected:
            self.ml_optimal_model = None
            self.ml_optimal_model_file = None

        self._notify("Cache is clearing...")

        errors: list[str] = []

        def remove_path(path: str) -> None:
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                elif os.path.isfile(path):
                    os.remove(path)
            except FileNotFoundError:
                pass
            except Exception as exc:
                errors.append(f"{path}: {exc}")

        for key in selected:
            if key == "plots_other":
                plots_root = os.path.join(base_dir, "plots")
                if os.path.isdir(plots_root):
                    for name in os.listdir(plots_root):
                        if name == "shap_values":
                            continue
                        remove_path(os.path.join(plots_root, name))
            elif key == "shap_values":
                remove_path(os.path.join(base_dir, "plots", "shap_values"))
            elif key == "acin_weights":
                remove_path(os.path.join(base_dir, "acin_weights.csv"))
            else:
                remove_path(os.path.join(base_dir, key))

        if errors:
            self._notify("Cache clear partial failed:\n" + "\n".join(errors), "error")
        else:
            self._notify("Cache cleared: " + ", ".join(selected))

    # ==================================================================
    # Generic information dialog
    # ==================================================================
    def _show_info_dialog(
        self,
        title: str,
        body_html: str,
        *,
        window_title: Optional[str] = None,
        details_html: Optional[str] = None,
        ask_html: Optional[str] = None,
        icon=QStyle.SP_MessageBoxWarning,
        buttons: tuple[str, ...] = ("Ok",),
        default_button: str = "Ok",
        min_width: int = 520,
    ) -> int:
        dialog = QDialog(self)
        dialog.setWindowTitle(window_title or title)
        dialog.setMinimumWidth(min_width)
        dialog.setStyleSheet(self.DIALOG_QSS)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        icon_label = QLabel()
        icon_label.setFixedSize(24, 24)
        icon_label.setPixmap(self.style().standardIcon(icon).pixmap(24, 24))
        header.addWidget(icon_label, 0, Qt.AlignVCenter)

        title_label = QLabel(title)
        title_label.setStyleSheet(
            "font-family: 'Consolas'; font-size: 15px; font-weight: bold; color: #e8eef8;"
        )
        header.addWidget(title_label, 1, Qt.AlignVCenter)
        layout.addLayout(header)

        body_label = QLabel(body_html)
        body_label.setTextFormat(Qt.RichText)
        body_label.setWordWrap(True)
        layout.addWidget(body_label)

        if details_html:
            details_label = QLabel(details_html)
            details_label.setTextFormat(Qt.RichText)
            details_label.setWordWrap(True)
            layout.addWidget(details_label)

        if ask_html:
            ask_label = QLabel(ask_html)
            ask_label.setTextFormat(Qt.RichText)
            ask_label.setWordWrap(True)
            layout.addWidget(ask_label)

        button_row = QHBoxLayout()
        button_row.addStretch()
        multi = len(buttons) > 1
        for index, text in enumerate(buttons):
            button = make_dialog_button(text, default=(text == default_button))
            if multi and index == 0:
                button.clicked.connect(dialog.reject)
            else:
                button.clicked.connect(dialog.accept)
            button_row.addWidget(button)
        layout.addLayout(button_row)

        return dialog.exec()

    # ==================================================================
    # Qt event filter
    # ==================================================================
    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.Resize:
            for body_name in ("mol_page_body", "agent_page_body"):
                body = getattr(self, body_name, None)
                if body is not None and obj is body.parentWidget():
                    body.setGeometry(obj.rect())
                    if body_name == "mol_page_body":
                        self._place_mol_overlays()
                    else:
                        self._place_agent_overlays()
        status_input = getattr(self, "txt_status_message", None)
        if status_input is not None and event.type() == QEvent.Type.MouseButtonRelease:
            viewport = status_input.viewport()
            if obj is status_input or obj is viewport:
                self.show_state_log()
                return True
        if obj is getattr(self, "btn_bg_toggle", None):
            if event.type() == QEvent.Type.Enter:
                label = getattr(self, "lbl_home_version", None)
                if label is not None:
                    label.hide()
            elif event.type() == QEvent.Type.Leave:
                label = getattr(self, "lbl_home_version", None)
                if label is not None:
                    label.show()
        if obj is getattr(self, "txt_mol_smiles", None) and event.type() == QEvent.Type.Resize:
            self._place_mol_overlays()
        if obj is getattr(self, "txt_agent_input", None) and event.type() == QEvent.Type.Resize:
            button = getattr(self, "btn_agent_load_report", None)
            if button is not None and button.parentWidget() is obj:
                button.move(obj.width() - 38, obj.height() - 38)
                button.raise_()
        if obj is getattr(self, "frm_navigation", None):
            if event.type() == QEvent.Type.HoverEnter:
                self._start_animation(
                    anim=self.navigation_animation,
                    obj=obj,
                    end_width=self.navigation_expanded_width,
                )
                return True
            if event.type() == QEvent.Type.HoverLeave:
                self._start_animation(
                    anim=self.navigation_animation,
                    obj=obj,
                    end_width=self.navigation_collapsed_width,
                )
                return True

        if obj is getattr(self, "txt_agent_input", None) and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                if event.modifiers() & Qt.ShiftModifier:
                    return False
                self.send_agent_message()
                return True

        model_combos = (
            getattr(self, "cmb_eval_shap_model", None),
            getattr(self, "cmb_agent_shap_model", None),
            getattr(self, "cmb_pred_shap_model", None),
        )
        if obj is not None and obj in model_combos:
            if event.type() == QEvent.Type.MouseButtonPress:
                obj.blockSignals(True)
                obj.clear()
                models_dir = os.path.join(self.get_base_dir(), "ml_models")
                from ml_training import resolve_model
                if resolve_model(models_dir, "Optimal") is not None:
                    obj.addItem("Optimal")
                for info in _model_list(models_dir):
                    stem = info["stem"]
                    if stem != "Optimal":
                        obj.addItem(stem)
                obj.setCurrentIndex(-1)
                obj.blockSignals(False)
                obj.lineEdit().clear()

        if event.type() == QEvent.Type.MouseButtonPress and getattr(
                self, "_settings_panels", None) and QApplication.activePopupWidget() is None:
            global_pos = (event.globalPosition().toPoint()
                          if hasattr(event, "globalPosition") else event.globalPos())
            for panel, button, toggle, flag_name in list(self._settings_panels):
                if not getattr(self, flag_name, False):
                    continue
                in_panel = panel.rect().contains(panel.mapFromGlobal(global_pos))
                in_button = button.rect().contains(button.mapFromGlobal(global_pos))
                if not in_panel and not in_button:
                    toggle()
        return super().eventFilter(obj, event)

    @staticmethod
    def _start_animation(anim: QVariantAnimation, obj, end_width: int) -> None:
        anim.stop()
        anim.setStartValue(obj.width())
        anim.setEndValue(end_width)
        anim.start()

    def _make_menu(self, parent=None) -> QMenu:
        menu = QMenu(parent if parent is not None else self)
        menu.setStyleSheet(self.MENU_QSS)
        return menu

    def _find_child_widget(self, widget_type, name: str):
        try:
            widget = self.central_widget.findChild(widget_type, name)
        except AttributeError:
            print(f"FATAL: central_widget is None when searching widget {name}")
            return None
        if widget is None:
            print(f"WARNING: Cannot find child widget: {name}.")
        return widget

    def _bind_agent_text_field(self, widget_name: str, env_var: str, placeholder: str) -> QPlainTextEdit:
        widget = self._find_child_widget(QPlainTextEdit, widget_name)
        if widget is None:
            raise RuntimeError(f"UI widget not found: {widget_name}")
        widget.setPlainText(os.getenv(env_var, "").strip())
        widget.setPlaceholderText(placeholder)
        widget.setLineWrapMode(QPlainTextEdit.NoWrap)
        return widget

    @staticmethod
    def get_base_dir() -> str:
        if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
            return os.path.dirname(os.path.realpath(sys.executable))
        return os.path.dirname(os.path.realpath(os.path.abspath(__file__)))


# ===========================================================================
# Module-level workers
# ===========================================================================
def merge_worker(exp_df, smiles_df, mol_prop_df, base_dir):
    """Merge experiment and SMILES data, writing ml_inputs.csv / dl_inputs.csv."""
    from mol_calc import MolCalc

    try:
        exp_df = exp_df.copy()
        smiles_df = smiles_df.copy()
        mol_prop_df = None if mol_prop_df is None else mol_prop_df.copy()

        ml_inputs, dl_inputs = MolCalc.transform(
            experiment_condition=exp_df,
            smiles=smiles_df,
            mol_prop=mol_prop_df,
        )
        ml_inputs.to_csv(os.path.join(base_dir, "ml_inputs.csv"), index=False)
        dl_inputs.to_csv(os.path.join(base_dir, "dl_inputs.csv"), index=False)
        return {"ml_inputs": ml_inputs, "dl_inputs": dl_inputs, "error": None}
    except Exception as exc:
        traceback.print_exc()
        self.status_signal.emit('A background task failed. See the state log for details.', 'error')
        return {"error": str(exc)}


def mol_calc_worker(
    smiles_df, output_dir, method, basis_set, opt, freq, tightscf,
    ncore, cpu_usage, multithreading, seed, message_queue,
):
    """Drive a MolCalc run from inside a child process."""
    os.chdir(output_dir)
    from mol_calc import MolCalc

    calculator = MolCalc(
        smiles=smiles_df,
        method=method,
        basis_set=basis_set,
        opt=opt,
        freq=freq,
        tightscf=tightscf,
        ncore=ncore,
        multithreading=multithreading,
        cpu_usage=cpu_usage,
        random_seed=seed,
        mol_calc_queue=message_queue,
    )
    calculator.mol_calc(output_path=output_dir)


def _cv_groups(experiment: pd.DataFrame, features: pd.DataFrame) -> dict:
    s1 = experiment["SAM_1"].astype(str).to_numpy()
    s2 = experiment["SAM_2"].astype(str).to_numpy()
    composition = (features.round(10).astype(str)
                   .agg("|".join, axis=1).to_numpy())
    pair = np.array([f"{min(a, b)}||{max(a, b)}" for a, b in zip(s1, s2)])
    return {"composition": composition, "pair": pair, "mol1": s1, "mol2": s2}


def _model_meta(models_dir: str, ident: str):
    from ml_training import read_model_meta
    return read_model_meta(models_dir, ident)


def _model_list(models_dir: str) -> list:
    from ml_training import list_models
    return list_models(models_dir)


def ml_worker(base_dir, message_queue, x_train, x_test, y_train, y_test,
              selection_flags, init_points, iterations, seed,
              cv_scheme="Random", groups=None, split_label="", name_suffix=""):
    """Drive an AutoML run from inside a child process."""
    from ml_training import AutoML
    sys.stdout = QueueWriter(message_queue)
    models = AutoML(
        x_train, x_test, y_train, y_test, base_dir,
        queue=message_queue,
        params_lr=selection_flags[0], params_ridge=selection_flags[1],
        params_svr=selection_flags[2], params_knn=selection_flags[3],
        params_dtr=selection_flags[4], params_rf=selection_flags[5],
        params_et=selection_flags[6], params_gbdt=selection_flags[7],
        params_ada=selection_flags[8], params_xgb=selection_flags[9],
        params_lgbm=selection_flags[10], params_cat=selection_flags[11],
        n_jobs=-1,
        optzr_init_points=init_points, optzr_n_iter=iterations,
        random_state=seed, cv_scheme=cv_scheme, groups=groups,
        split_label=split_label, name_suffix=name_suffix,
    )
    models.train()
    return


def dl_worker(base_dir, message_queue, x_train, x_test, y_train, y_test,
              epoch, early_stop_threshold, device, batch, lr, dropout, random_state):
    """Drive an ACIN training run from inside a child process."""
    from dl_training import ACINTraining
    import torch
    random.seed(random_state)
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    torch.cuda.manual_seed_all(random_state)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    sys.stdout = QueueWriter(message_queue)
    if device.strip().lower() in {"gpu", "auto"}:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device.strip() == "CPU":
        device = "cpu"
    else:
        device = "cpu"

    ACINTraining(
        x_train=x_train, y_train=y_train,
        x_test=x_test, y_test=y_test,
        device=device, lr=lr, epoch=epoch, dropout=dropout,
        batch_size=batch, early_stop_threshold=early_stop_threshold,
        queue=message_queue, base_dir=base_dir,
    )
    return


def run_pool_with_stop(func, args=(), kwds=None, stop_event=None, poll=0.05):
    """Execute 'func' in a single-worker pool, returning '-1' if stopped."""
    kwds = kwds or {}
    with Pool(processes=1) as pool:
        result = pool.apply_async(func, args=args, kwds=kwds)
        while not result.ready():
            if stop_event is not None and stop_event.wait(poll):
                pool.terminate()
                pool.join()
                return -1
        return result.get()


def rank_worker(top_k, substructure_dir, show_index_text, show_weight_text,
                dpi=100, text_format="KRFP ", weights_path=None):
    """Render the top-K KRFP substructures as RDKit PNGs."""
    from acin_spectrum import render_top_k_substructures

    path = weights_path or "acin_weights.csv"
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} not found - run DL training to generate it")
    weights = pd.read_csv(path)
    render_top_k_substructures(
        weights,
        substructure_dir,
        top_k=top_k,
        dpi=dpi,
        show_index_text=show_index_text,
        show_weight_text=show_weight_text,
        text_format=text_format,
    )
    return substructure_dir


def analyse_worker(models_path, train_size, random_state, analysis_model,
                   fitting_model, descriptor_top_n=20, dpi_beeswarm=500,
                   dpi_deps=300, base_dir=None):
    from sklearn.model_selection import train_test_split
    """Generate SHAP beeswarm and dependency plots for one model."""
    import ml_eval
    candidates = []
    if base_dir:
        candidates.append(os.path.join(base_dir, "ml_inputs.csv"))
        candidates.append(os.path.join(os.path.dirname(base_dir),
                                       "ml_inputs.csv"))
    candidates.append("ml_inputs.csv")
    data_path = next((path for path in candidates if os.path.isfile(path)), None)
    if data_path is None:
        raise FileNotFoundError(
            "ml_inputs.csv not found; run the data merge first")
    dataset = pd.read_csv(data_path)
    x = dataset.iloc[:, :-1]
    y = dataset.iloc[:, -1]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=train_size, shuffle=True, random_state=random_state
    )
    plots = ml_eval.ME(
        models_path, x, y, x_train, y_train, x_test, y_test,
        random_state=random_state, base_dir=base_dir,
    )
    beeswarm_path = plots.beeswarm(
        model_sel=analysis_model, max_display=descriptor_top_n, dpi=dpi_beeswarm
    )
    dependencies_dir = plots.deps(
        model_sel=analysis_model, fitting_model=fitting_model, dpi=dpi_deps
    )
    return {
        "path": beeswarm_path,
        "dir": dependencies_dir,
        "shap_values": plots.shap_values,
    }


def agent_worker(command_queue, message_queue, stop_event, api_key, base_url,
                 llm_model, temperature, max_tokens,
                 descriptor_top_n, thinking, base_dir):
    """Long-running MSECAgent event loop."""
    from msec import MSECAgent
    agent = MSECAgent(
        q=message_queue,
        stop_event=stop_event,
        api_key=api_key,
        base_url=base_url,
        model=llm_model,
        temperature=temperature,
        max_tokens=max_tokens,
        descriptor_top_n=descriptor_top_n,
        thinking=thinking,
    )

    while True:
        try:
            item = command_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        except (EOFError, OSError):
            break
        if item is None:
            continue
        try:
            command, payload = item
        except (TypeError, ValueError):
            continue

        if stop_event.is_set():
            stop_event.clear()

        if command == "init":
            try:
                payload_list = list(payload)
                thinking_now = payload_list[-1]
                pool_size, max_rec = int(payload_list[7]), int(payload_list[8])
                (
                    models_path,
                    train_size,
                    random_state,
                    agent_model_sel,
                    fitting_model,
                    substructure_top_k,
                    acin_substructure_weight,
                ) = payload_list[:7]

                if acin_substructure_weight is None:
                    raise RuntimeError(
                        "acin_weights.csv is missing - run DL training first")
                agent.thinking = bool(thinking_now)
                agent.pool_size = max(1, pool_size)
                agent.max_recommendations = max(1, min(max_rec, pool_size))

                temp_substructure_dir = os.path.join(base_dir, "substructures")
                temp_beeswarm_dir = os.path.join(base_dir, "beeswarm")
                temp_dependencies_dir = os.path.join(base_dir, "dependencies")
                os.makedirs(temp_substructure_dir, exist_ok=True)
                os.makedirs(temp_beeswarm_dir, exist_ok=True)
                os.makedirs(temp_dependencies_dir, exist_ok=True)

                weights_candidates = [
                    os.path.join(base_dir, "acin_weights.csv"),
                    os.path.join(os.path.dirname(base_dir),
                                 "acin_weights.csv"),
                    "acin_weights.csv",
                ]
                weights_path = next(
                    (path for path in weights_candidates
                     if os.path.isfile(path)),
                    weights_candidates[1])
                pool = Pool(processes=2)
                substructure_result = pool.apply_async(
                    rank_worker,
                    args=(substructure_top_k, temp_substructure_dir,
                          True, False, 50, "krfp_"),
                    kwds={"weights_path": weights_path},
                )
                analysis_result = pool.apply_async(
                    analyse_worker,
                    args=(models_path, train_size, random_state, agent_model_sel, fitting_model),
                    kwds={
                        "descriptor_top_n": descriptor_top_n,
                        "dpi_beeswarm": 50,
                        "dpi_deps": 50,
                        "base_dir": base_dir,
                    },
                )
                stopped = False
                while True:
                    if stop_event.is_set():
                        pool.terminate()
                        pool.join()
                        message_queue.put("_End")
                        stopped = True
                        break
                    if substructure_result.ready() and analysis_result.ready():
                        break
                    time.sleep(0.05)

                if stopped:
                    continue

                substructure_dir = substructure_result.get()
                analysis = analysis_result.get()

                agent.run_pipeline(
                    shap_dependency_img_path=analysis["dir"],
                    substructure_img_path=substructure_dir,
                    df_shap_descriptor_vec=analysis["shap_values"],
                    acin_substructure_weight=acin_substructure_weight.T,
                )

                shutil.rmtree(temp_substructure_dir)
                shutil.rmtree(temp_beeswarm_dir)
                shutil.rmtree(temp_dependencies_dir)
            except Exception as exc:
                traceback.print_exc()
                message_queue.put("_Error_" + f"Error: {exc}")
            finally:
                if stop_event.is_set():
                    stop_event.clear()
                message_queue.put("_End")

        elif command == "guide_start":
            try:
                agent.start_guide()
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                message_queue.put("_guide_end:FAILED")

        elif command == "tool_result":
            try:
                agent.handle_tool_result(payload)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                message_queue.put("_guide_end:FAILED")

        elif command == "guide_cancel":
            agent.cancel_guide(payload or "CANCELLED")

        elif command == "guide_summary":
            agent.request_summary(payload or "CANCELLED")

        elif command == "conv":
            try:
                text, thinking_now = payload
                agent.thinking = bool(thinking_now)
                agent.multi_turn_conv(text)
            except Exception as exc:
                traceback.print_exc()
                self.status_signal.emit('A background task failed. See the state log for details.', 'error')
                message_queue.put("_Error_" + f"Error: {exc}")
            finally:
                message_queue.put("_End")


def predict_worker(models_path, train_size, random_state, prediction_model,
                   data, base_dir):
    from sklearn.model_selection import train_test_split
    """Predict PCE from a mixture-condition DataFrame and produce its waterfall plot."""
    import ml_eval
    import joblib

    dataset = pd.read_csv("ml_inputs.csv")
    x = dataset.iloc[:, :-1]
    y = dataset.iloc[:, -1]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=train_size, shuffle=True, random_state=random_state
    )

    from ml_training import resolve_model
    model_file = resolve_model(models_path, prediction_model)
    if model_file is None:
        raise FileNotFoundError(f"model not found: {prediction_model}")
    shap_model = joblib.load(model_file)
    predicted_pce = shap_model.predict(data)

    plots = ml_eval.ME(
        models_path, x, y, x_train, y_train, x_test, y_test,
        random_state=random_state, base_dir=base_dir,
    )
    waterfall_path = plots.waterfall(prediction_model, data=data)
    return {"path": waterfall_path, "predicted_pce": predicted_pce}
