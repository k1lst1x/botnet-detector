from django import template

register = template.Library()


@register.filter
def get_item(mapping, key):
    if isinstance(mapping, dict):
        return mapping.get(key)
    return None


@register.filter
def pct(value):
    if value is None:
        return "—"
    return f"{value * 100:.1f} %"


@register.filter
def num3(value):
    if value is None:
        return "—"
    return f"{value:.3f}"


@register.filter
def ci_range(ci):
    if not ci or len(ci) != 2:
        return "—"
    return f"[{ci[0]:.3f}; {ci[1]:.3f}]"


@register.filter
def label_tone(label):
    if label == "Бот":
        return "bot"
    if label == "Человек":
        return "human"
    if label == "Неопределённо":
        return "running"
    return ""
