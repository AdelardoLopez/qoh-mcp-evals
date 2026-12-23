"""MCP App: almacén QoH en 3D dentro del chat (datos sintéticos).

Servidor aparte a propósito: el agente evaluado usa `qoh_mcp_server.py`, y añadirle
una quinta tool cambiaría el sistema medido e invalidaría los resultados del README.
Aquí se reutilizan sus tools y se añade `show_warehouse_3d`, con vista interactiva.

    python qoh_app_server.py                 # stdio
    python qoh_app_server.py --http          # http://127.0.0.1:8000/mcp

Requiere el SDK mcp 2.x:  pip install -r requirements-app.txt
"""

import argparse
from pathlib import Path
from typing import Literal, TypedDict

from mcp.server.apps import Apps
from mcp.server.mcpserver import MCPServer

import qoh_mcp_server as qoh

VIEW_URI = "ui://qoh/warehouse-3d.html"
VIEW_PATH = Path(__file__).parent / "app" / "warehouse-3d.html"


class Item(TypedDict):
    sku: str
    description: str
    warehouse: str
    qty_physical: int
    qty_virtual: int
    reorder_point: int
    price: float
    ratio: float
    below_reorder: bool
    units_short: int


class Warehouse3D(TypedDict):
    summary: str
    updated_at: str
    focus: str
    below_reorder_count: int
    items: list[Item]


apps = Apps()


@apps.tool(resource_uri=VIEW_URI, title="Almacén 3D")
def show_warehouse_3d(focus: Literal["all", "low_stock"] = "all",
                      warehouse: Literal["A", "B"] | None = None) -> Warehouse3D:
    """Muestra el almacén en 3D, interactivo. Úsala cuando el usuario quiera VER el stock
    o pregunte qué está bajo mínimos. focus="low_stock" resalta solo lo que está por debajo
    del punto de reposición. 'ratio' = stock físico / punto de reposición (menor de 1: bajo
    mínimos); 'units_short' = unidades que faltan para llegar al punto de reposición."""
    rows = [r for r in qoh._load() if warehouse is None or r["warehouse"] == warehouse]
    items: list[Item] = []
    for r in rows:
        qty, rop = r["qty_physical"], r["reorder_point"]
        items.append({
            "sku": r["sku"], "description": r["description"], "warehouse": r["warehouse"],
            "qty_physical": qty, "qty_virtual": r["qty_virtual"], "reorder_point": rop,
            "price": r["price"], "ratio": round(qty / rop, 3) if rop else 0.0,
            "below_reorder": qty < rop, "units_short": max(rop - qty, 0),
        })
    low = sorted((i for i in items if i["below_reorder"]), key=lambda i: i["ratio"])
    detail = "; ".join(f"{i['sku']} ({i['warehouse']}): {i['qty_physical']} de {i['reorder_point']}"
                       for i in low)
    return {
        "summary": (f"{len(low)} de {len(items)} posiciones por debajo del punto de reposición"
                    + (f": {detail}." if low else ".")),
        "updated_at": max((r["updated_at"] for r in rows), default=""),
        "focus": focus,
        "below_reorder_count": len(low),
        "items": items,
    }


apps.add_html_resource(VIEW_URI, VIEW_PATH.read_text(encoding="utf-8"),
                       title="Almacén QoH 3D", prefers_border=True)

mcp = MCPServer("qoh-stock-3d", extensions=[apps])
for tool in (qoh.get_stock, qoh.list_stock_discrepancies,
             qoh.list_price_discrepancies, qoh.list_low_stock):
    mcp.tool()(tool)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="servir por HTTP en vez de stdio")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", port=args.port, stateless_http=True)
    else:
        mcp.run()
