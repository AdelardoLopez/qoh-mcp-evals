"""Genera expected.json con las respuestas del servidor Python, para comparar el Worker con él.

    python worker/test/make_expected.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import qoh_app_server as app  # noqa: E402
import qoh_mcp_server as qoh  # noqa: E402

CASES = [
    ("show_warehouse_3d", {}), ("show_warehouse_3d", {"focus": "low_stock"}),
    ("show_warehouse_3d", {"warehouse": "A"}), ("show_warehouse_3d", {"warehouse": "B"}),
    *[("get_stock", {"sku": s}) for s in sorted({r["sku"] for r in qoh._load()})],
    ("get_stock", {"sku": " cbl-1042 ", "warehouse": "B"}), ("get_stock", {"sku": "XYZ-9999"}),
    ("list_stock_discrepancies", {}), ("list_stock_discrepancies", {"min_diff": 10, "warehouse": "A"}),
    ("list_price_discrepancies", {}), ("list_low_stock", {}), ("list_low_stock", {"limit": 3}),
    ("inventory_summary", {}), ("restock_prompt", {}), ("restock_prompt", {"warehouse": "a"}),
]


def expected():
    out = []
    for name, args in CASES:
        res = getattr(app if hasattr(app, name) else qoh, name)(**args)
        out.append({"tool": name, "args": args, "expected": {"result": res} if isinstance(res, list) else res})
    return out


if __name__ == "__main__":
    text = json.dumps(expected(), ensure_ascii=False, indent=1) + "\n"
    (Path(__file__).parent / "expected.json").write_text(text, encoding="utf-8")
