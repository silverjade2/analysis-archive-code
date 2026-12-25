"""사이트 톤 (Pretendard, 팔레트, webp 저장)

그림을 그리는 폴더마다 같은 파일 + 여기만 SEQUENTIAL. 한쪽 고치면 나머지도
"""

import io
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

matplotlib.use("Agg")

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures" / "site"
W, DPI = 7.2, 200  # 1440px. 본문 폭 720px의 두 배라 글자 pt가 화면에서 일정함
BLUE, ORANGE, GRAY, LIGHT, DARK = "#5B6B7A", "#9E3D22", "#B4B2A9", "#e4e4e7", "#18181b"
LIGHT_BLUE, LIGHT_ORANGE, MUTED, RED = "#bfdbfe", "#fed7aa", "#71717a", "#9E3D22"
# 범주 많을 때만 (화자 8명, 감정 7종). tailwind 600
CAT8 = ["#2563eb", "#ea580c", "#16a34a", "#7c3aed", "#db2777", "#ca8a04", "#0891b2", "#52525b"]
# 원래 파랑/빨강 유지
DIVERGING = LinearSegmentedColormap.from_list("site_diverging", ["#2563eb", "#ffffff", "#dc2626"])
# 히트맵용 단색 계열, 연회색에서 슬레이트, 먹색으로
SEQUENTIAL = LinearSegmentedColormap.from_list("site_sequential", ["#f4f4f5", BLUE, DARK])


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in list(Path.home().glob("Library/Fonts/Pretendard-*.otf")) + list(
        Path("/Library/Fonts").glob("Pretendard-*.otf")
    ):
        font_manager.fontManager.addfont(str(f))
    have = any("Pretendard" in f.name for f in font_manager.fontManager.ttflist)
    plt.rcParams.update(
        {
            "font.family": "Pretendard" if have else "AppleGothic",
            "font.size": 10.5,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a1a1aa",
            "axes.labelcolor": "#3f3f46",
            "xtick.color": "#52525b",
            "ytick.color": "#52525b",
            "axes.titlesize": 11.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlecolor": "#18181b",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.frameon": False,
            "grid.color": "#e4e4e7",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.constrained_layout.use": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    return have


def head(ax, name="", unit=""):
    """패널 이름은 굵게, y축 뜻은 그 아래 가로로 (세로쓰기 대신)"""
    if name:
        ax.set_title(name, pad=20 if unit else 8)
    if unit:
        ax.annotate(
            unit, (0, 1), xytext=(0, 6), textcoords="offset points", xycoords="axes fraction", fontsize=10, color=MUTED
        )


def save(fig, name):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(OUT / f"{name}.webp", "WEBP", quality=88, method=6)
    img.save(OUT / f"{name}.png")
    plt.close(fig)
    print(f"saved {name}.webp  {img.size[0]}x{img.size[1]}")
