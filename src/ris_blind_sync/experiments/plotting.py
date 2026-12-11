"""Plot style shared by the paper and measured-data figures."""

from matplotlib import font_manager


def experiment_style(font_dir):
    if font_dir:
        for file in font_dir.iterdir():
            if file.suffix.lower() in {".ttf", ".otf"}:
                font_manager.fontManager.addfont(file)
    family = "Times New Roman"
    try:
        for style in ("normal", "italic"):
            font_manager.findfont(font_manager.FontProperties(family=family, style=style),
                                  fallback_to_default=False)
    except ValueError:
        if font_dir:
            raise
        family = "Liberation Serif"
    return {
        "font.family": family, "font.size": 8.4,
        "mathtext.fontset": "custom", "mathtext.rm": family,
        "mathtext.cal": family + ":italic", "mathtext.it": family + ":italic", "mathtext.bf": family + ":bold",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#363636", "axes.linewidth": .65,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.spines.bottom": True, "axes.spines.left": True,
        "xtick.top": True, "xtick.bottom": True, "xtick.labeltop": False,
        "ytick.right": True, "ytick.left": True, "ytick.labelright": False,
        "axes.grid": True, "axes.grid.axis": "both", "axes.axisbelow": True,
        "grid.color": "#dadada", "grid.alpha": 1, "grid.linestyle": ":",
        "grid.linewidth": .5, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "lines.linewidth": 1.2, "lines.markersize": 3.6,
        "legend.framealpha": 1, "legend.fancybox": False,
        "legend.edgecolor": "#bcbcbc", "legend.facecolor": "white",
    }
