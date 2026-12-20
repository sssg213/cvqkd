"""Redraw the existing Gardner/Godard S-curves in a paper-style layout.

The detector measurements are read from the existing formal CSV.  This script
only changes the display normalization and figure styling; it does not rerun or
modify either timing-error detector.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE_CSV = ROOT / "final" / "results" / "gardner_godard_s_curves.csv"
OUTPUT_DIR = ROOT / "final" / "results" / "ted_s_curve_paper_style"
OUTPUT_CSV = OUTPUT_DIR / "gardner_godard_s_curves_paper_style.csv"
OUTPUT_PNG = OUTPUT_DIR / "gardner_godard_s_curves_paper_style.png"
OUTPUT_PDF = OUTPUT_DIR / "gardner_godard_s_curves_paper_style.pdf"
OUTPUT_METADATA = OUTPUT_DIR / "test_metadata.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_fonts() -> font_manager.FontProperties:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    candidates = [
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return font_manager.FontProperties(fname=str(candidate), size=10)
    return font_manager.FontProperties(family="sans-serif", size=10)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(SOURCE_CSV)
    required = {
        "phase_offset_ui",
        "gardner_error_normalized",
        "godard_error_normalized_common_polarity",
        "ideal_error_normalized",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    plotted = pd.DataFrame(
        {
            "phase_offset_ui": data["phase_offset_ui"],
            "gardner_normalized_error": data["gardner_error_normalized"],
            "godard_normalized_error": data[
                "godard_error_normalized_common_polarity"
            ],
            "ideal_normalized_error": data["ideal_error_normalized"],
        }
    )
    plotted.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    chinese_font = configure_fonts()
    figure, axis = plt.subplots(figsize=(5.15, 5.0), constrained_layout=True)

    axis.plot(
        plotted["phase_offset_ui"],
        plotted["gardner_normalized_error"],
        color="#0000E8",
        linewidth=1.9,
        linestyle="-",
        label="Gardner",
        zorder=4,
    )
    axis.plot(
        plotted["phase_offset_ui"],
        plotted["godard_normalized_error"],
        color="#E31A1C",
        linewidth=1.8,
        linestyle="-",
        label="Godard",
        zorder=5,
    )
    axis.plot(
        plotted["phase_offset_ui"],
        plotted["ideal_normalized_error"],
        color="black",
        linewidth=1.6,
        linestyle="-",
        label="理想值",
        zorder=3,
    )

    axis.set_xlim(-0.5, 0.5)
    axis.set_ylim(-1.02, 1.02)
    axis.set_box_aspect(0.90)
    axis.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    axis.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axis.xaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    axis.yaxis.set_minor_locator(ticker.MultipleLocator(0.25))
    axis.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    axis.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    axis.set_xlabel("采样相位偏移 / UI", fontproperties=chinese_font, fontsize=11)
    axis.set_ylabel("归一化鉴相误差", fontproperties=chinese_font, fontsize=11)

    axis.grid(
        True,
        which="major",
        color="black",
        linewidth=0.85,
        linestyle=(0, (2.2, 3.0)),
        alpha=0.82,
        zorder=0,
    )
    for spine in axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.7)
    axis.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=True,
        right=True,
        length=5.5,
        width=1.35,
        pad=5,
    )
    axis.tick_params(
        axis="both",
        which="minor",
        direction="in",
        top=True,
        right=True,
        length=3.2,
        width=1.05,
    )

    legend = axis.legend(
        loc="upper left",
        bbox_to_anchor=(0.065, 0.925),
        frameon=True,
        framealpha=1.0,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        prop=font_manager.FontProperties(family="Times New Roman", size=9.5),
        handlelength=3.0,
        handletextpad=0.55,
        borderpad=0.65,
        labelspacing=0.42,
    )
    legend.get_frame().set_linewidth(1.0)
    for text in legend.get_texts():
        if text.get_text() == "理想值":
            text.set_fontproperties(chinese_font)

    figure.savefig(OUTPUT_PNG, dpi=600, facecolor="white")
    figure.savefig(OUTPUT_PDF, facecolor="white")
    plt.close(figure)

    metadata = {
        "purpose": "paper-style redraw of the existing Gardner/Godard S-curves",
        "source_csv": str(SOURCE_CSV.relative_to(ROOT)),
        "source_csv_sha256": sha256(SOURCE_CSV),
        "detector_measurements_recomputed": False,
        "display_normalization": (
            "The existing normalized detector values are plotted unchanged; "
            "each detector curve has unit maximum absolute value."
        ),
        "ideal_reference": "normalized_error = 2 * phase_offset_ui",
        "gardner_source_column": "gardner_error_normalized",
        "godard_source_column": "godard_error_normalized_common_polarity",
        "outputs": [
            OUTPUT_CSV.name,
            OUTPUT_PNG.name,
            OUTPUT_PDF.name,
        ],
    }
    OUTPUT_METADATA.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
