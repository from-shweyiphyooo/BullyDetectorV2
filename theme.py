"""theme.py - Modern dashboard colour system."""

DARK = {
    "bg":        "#111827",
    "panel":     "#1F2937",
    "card":      "#1F2937",
    "card2":     "#374151",
    "border":    "#374151",
    "green":     "#10B981",
    "green_dim": "#059669",
    "red":       "#EF4444",
    "red_dim":   "#DC2626",
    "red_bg":    "#1F1515",
    "yellow":    "#F59E0B",
    "blue":      "#3B82F6",
    "purple":    "#8B5CF6",
    "text":      "#F9FAFB",
    "text2":     "#D1D5DB",
    "muted":     "#9CA3AF",
    "wave":      "#0F172A",
    "nav":       "#0F172A",
}

LIGHT = {
    "bg":        "#F3F4F6",
    "panel":     "#FFFFFF",
    "card":      "#FFFFFF",
    "card2":     "#F9FAFB",
    "border":    "#E5E7EB",
    "green":     "#059669",
    "green_dim": "#047857",
    "red":       "#DC2626",
    "red_dim":   "#B91C1C",
    "red_bg":    "#FEF2F2",
    "yellow":    "#D97706",
    "blue":      "#2563EB",
    "purple":    "#7C3AED",
    "text":      "#111827",
    "text2":     "#374151",
    "muted":     "#6B7280",
    "wave":      "#E5E7EB",
    "nav":       "#1F2937",
}

_mode = "dark"
C = dict(DARK)

def set_mode(mode):
    global _mode, C
    _mode = mode
    C.clear()
    C.update(DARK if mode == "dark" else LIGHT)

def is_dark():
    return _mode == "dark"