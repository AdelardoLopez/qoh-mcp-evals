"""MCP App: almacén QoH en 3D dentro del chat (datos sintéticos).

Servidor aparte a propósito: el agente evaluado usa `qoh_mcp_server.py`, y añadirle
una quinta tool cambiaría el sistema medido e invalidaría los resultados del README.
Aquí se reutilizan sus tools y se añaden las otras dos primitivas de MCP:
  - tool `show_warehouse_3d`, con vista interactiva       (la decide el modelo)
  - resources `qoh://summary` y `qoh://sku/{sku}`          (los adjunta la aplicación)
  - prompt `weekly_restock_report`                         (lo elige el usuario)

    python qoh_app_server.py                 # stdio
    python qoh_app_server.py --http          # http://127.0.0.1:8000/mcp

Requiere el SDK mcp 2.x:  pip install -r requirements-app.txt
"""

import argparse
import json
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


def inventory_summary() -> dict:
    """Agregado del inventario: lo que cabe en contexto aunque haya miles de SKUs."""
    rows = qoh._load()
    warehouses = []
    for wh in sorted({r["warehouse"] for r in rows}):
        rs = [r for r in rows if r["warehouse"] == wh]
        warehouses.append({
            "warehouse": wh,
            "positions": len(rs),
            "qty_physical": sum(r["qty_physical"] for r in rs),
            "inventory_value": round(sum(round(r["qty_physical"] * r["price"], 2) for r in rs), 2),
            "below_reorder": sum(r["qty_physical"] < r["reorder_point"] for r in rs),
        })
    return {
        "updated_at": max((r["updated_at"] for r in rows), default=""),
        "skus": len({r["sku"] for r in rows}),
        "positions": len(rows),
        "below_reorder": sum(w["below_reorder"] for w in warehouses),
        "inventory_value": round(sum(w["inventory_value"] for w in warehouses), 2),
        "warehouses": warehouses,
    }


def restock_prompt(warehouse: str = "") -> str:
    """Texto del prompt de reposición. Solo nombra tools que existen (lo comprueba un test)."""
    wh = (warehouse or "").strip().upper()
    if wh not in ("", "A", "B"):
        raise ValueError('warehouse debe ser "A", "B" o vacío')
    scope = f"del almacén {wh}" if wh else "de los almacenes A y B"
    args = f'focus="low_stock", warehouse="{wh}"' if wh else 'focus="low_stock"'
    return (
        f"Prepara el informe de reposición semanal {scope}.\n"
        f"1. Llama a show_warehouse_3d con {args} para obtener las posiciones bajo mínimos y mostrarlas.\n"
        "2. Haz una tabla con: SKU, descripción, almacén, stock físico, punto de reposición y "
        "unidades que faltan (units_short), de más urgente a menos (ratio ascendente).\n"
        "3. Para cada SKU de la tabla, llama a get_stock sin almacén. Si el otro almacén tiene stock "
        "físico por encima de su punto de reposición, propón un traspaso en vez de una compra.\n"
        "4. Usa solo cifras devueltas por las tools: no calcules ni inventes ninguna. "
        "Si no hay posiciones bajo mínimos, dilo en una frase."
    )


apps.add_html_resource(VIEW_URI, VIEW_PATH.read_text(encoding="utf-8"),
                       title="Almacén QoH 3D", prefers_border=True)

mcp = MCPServer("qoh-stock-3d", extensions=[apps])
for tool in (qoh.get_stock, qoh.list_stock_discrepancies,
             qoh.list_price_discrepancies, qoh.list_low_stock):
    mcp.tool()(tool)


@mcp.resource("qoh://summary", name="inventory_summary", title="Resumen del inventario",
              description="Agregado por almacén: posiciones, unidades, valor y posiciones bajo mínimos.",
              mime_type="application/json")
def summary_resource() -> str:
    return json.dumps(inventory_summary(), ensure_ascii=False)


@mcp.resource("qoh://sku/{sku}", name="sku_stock", title="Stock de un SKU",
              description="Misma salida que la tool get_stock, para adjuntarla como contexto.",
              mime_type="application/json")
def sku_resource(sku: str) -> str:
    return json.dumps(qoh.get_stock(sku), ensure_ascii=False)


@mcp.prompt(name="weekly_restock_report", title="Informe de reposición semanal",
            description='Qué reponer esta semana. Argumento opcional: almacén "A" o "B".')
def weekly_restock_report(warehouse: str = "") -> str:
    return restock_prompt(warehouse)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="servir por HTTP en vez de stdio")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", port=args.port, stateless_http=True)
    else:
        mcp.run()
