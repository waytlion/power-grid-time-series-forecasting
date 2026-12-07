"""Colorblind-safe palette and fonts shared by all thesis figures."""

PALETTE = {
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "magenta": "#e87ba4",
    "green": "#008300",
    "violet": "#4a3aa7",
    "red": "#e34948",
}
PALETTE_ORDER = list(PALETTE.values())

# Computer Modern like the thesis text (cmr10 ships with matplotlib)
THESIS_RC = {
    "font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
}

OPT_LABELS = {"ac": "2-step AC", "dc": "2-step DC", "surrogate": "2-step surrogate", "e2e": "E2E"}
OPT_ORDER = ["ac", "dc", "surrogate", "e2e"]

# fixed color per arm
ARM_COLORS = {
    "ac": PALETTE["blue"],
    "dc": PALETTE["orange"],
    "surrogate": PALETTE["aqua"],
    "e2e": PALETTE["yellow"],
}
_FALLBACK_SLOTS = [c for c in PALETTE_ORDER if c not in ARM_COLORS.values()]


def arm_color(label: str):
    """Color of the optimizer keyword in `label` (e.g. "AC-2step" -> ac), None if none."""
    key = label.lower()
    for opt, color in ARM_COLORS.items():
        if opt in key:
            return color
    return None


def build_color_map(labels) -> dict:
    """Colors for labels: optimizer keyword first, else the next free palette color."""
    cmap, fallback_i = {}, 0
    for lb in labels:
        color = arm_color(lb)
        if color is None:
            color = _FALLBACK_SLOTS[fallback_i % len(_FALLBACK_SLOTS)]
            fallback_i += 1
        cmap[lb] = color
    return cmap
