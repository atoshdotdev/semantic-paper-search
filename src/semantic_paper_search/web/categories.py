import json
from pathlib import Path

# Labels are based on https://arxiv.org/category_taxonomy, with shorter names for
# common categories and historical codes present in the Cornell snapshot.
CATEGORY_GROUPS: dict[str, dict[str, str]] = json.loads(
    Path(__file__).with_name("arxiv_categories.json").read_text(encoding="utf-8")
)
CATEGORY_LABELS = {
    code: label
    for categories in CATEGORY_GROUPS.values()
    for code, label in categories.items()
}
FEATURED_CATEGORIES = ("cs.AI", "cs.LG", "cs.CL", "cs.CV", "cs.IR")


def category_label(code: str) -> str:
    return CATEGORY_LABELS.get(code, code)
