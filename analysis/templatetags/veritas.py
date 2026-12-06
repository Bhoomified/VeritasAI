from django import template

register = template.Library()


@register.filter
def get(d, key):
    try:
        return d.get(key) if hasattr(d, "get") else d[key]
    except (KeyError, IndexError, TypeError):
        return None


@register.filter
def pct(v, digits=0):
    try:
        return f"{float(v) * 100:.{int(digits)}f}%"
    except (TypeError, ValueError):
        return "—"


@register.filter
def pctnum(v):
    """0..1 -> 0..100 number for CSS widths (clamped)."""
    try:
        return round(max(0.0, min(1.0, float(v))) * 100, 2)
    except (TypeError, ValueError):
        return 0


@register.filter
def ms(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms"


@register.filter
def num(v, digits=2):
    try:
        return f"{float(v):.{int(digits)}f}"
    except (TypeError, ValueError):
        return "—"


@register.filter
def filesize(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if v < 1024:
            return f"{v:.0f} {unit}" if unit == "B" else f"{v:.1f} {unit}"
        v /= 1024
    return f"{v:.1f} TB"


STATE_ICON = {"likely_authentic": "shield-check", "likely_manipulated": "alert", "inconclusive": "help",
              "insufficient_faces": "face-off", "unsupported_video": "file-x", "model_unavailable": "cpu-off",
              "analysis_failed": "x-circle"}


@register.filter
def state_icon(state):
    return STATE_ICON.get(state, "clock")


@register.filter
def minus(a, b):
    try:
        return float(a) - float(b)
    except (TypeError, ValueError):
        return 0


@register.simple_tag
def band_left(thr, band):
    try:
        return round(max(0.0, float(thr) - float(band)) * 100, 2)
    except (TypeError, ValueError):
        return 0


@register.simple_tag
def band_width(thr, band):
    try:
        lo, hi = max(0.0, float(thr) - float(band)), min(1.0, float(thr) + float(band))
        return round((hi - lo) * 100, 2)
    except (TypeError, ValueError):
        return 0


@register.filter
def sci(v, digits=1):
    """Compact scientific notation for tiny measured values (e.g. ONNX parity error)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    return "0" if v == 0 else (f"{v:.{int(digits)}e}" if abs(v) < 1e-2 else f"{v:.3f}")
