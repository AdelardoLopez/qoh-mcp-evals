"""La MCP App anuncia su vista, da cifras correctas y sigue siendo útil en clientes de solo texto."""

import asyncio
import json
import re

import pytest

pytest.importorskip("mcp.server.apps", reason="MCP Apps requiere el SDK mcp 2.x")

from mcp import Client  # noqa: E402

import qoh_app_server as app  # noqa: E402
import qoh_mcp_server as qoh  # noqa: E402


def call(fn):
    async def go():
        async with Client(app.mcp) as c:
            return await fn(c)
    return asyncio.run(go())


def test_tool_points_to_view():
    tools = {t.name: t for t in call(lambda c: c.list_tools()).tools}
    assert tools["show_warehouse_3d"].meta["ui"]["resourceUri"] == app.VIEW_URI
    assert {"get_stock", "list_stock_discrepancies", "list_price_discrepancies", "list_low_stock"} < set(tools)


def test_view_is_self_contained():
    view = call(lambda c: c.read_resource(app.VIEW_URI)).contents[0]
    assert view.mime_type == "text/html;profile=mcp-app"
    assert "/*BUNDLE*/" not in view.text
    assert not re.search(r'(?:src|href)="https?://|from"https?://', view.text)


def test_low_stock_matches_eval_tool():
    res = call(lambda c: c.call_tool("show_warehouse_3d", {"focus": "low_stock"}))
    data = res.structured_content
    expected = {(r["sku"], r["warehouse"]) for r in qoh.list_low_stock(100) if r["ratio"] < 1}
    assert {(i["sku"], i["warehouse"]) for i in data["items"] if i["below_reorder"]} == expected
    assert data["below_reorder_count"] == len(expected) == 3
    # cliente sin interfaz: el texto lleva los mismos datos
    assert json.loads(res.content[0].text)["summary"] == data["summary"]


def test_warehouse_filter():
    data = call(lambda c: c.call_tool("show_warehouse_3d", {"warehouse": "B"})).structured_content
    assert {i["warehouse"] for i in data["items"]} == {"B"} and data["below_reorder_count"] == 0


def test_worker_fixture_is_current():
    """El Worker de Cloudflare se compara con estas respuestas: no pueden quedarse viejas."""
    import importlib.util
    from pathlib import Path

    path = Path(app.__file__).parent / "worker" / "test" / "make_expected.py"
    spec = importlib.util.spec_from_file_location("make_expected", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert json.loads((path.parent / "expected.json").read_text(encoding="utf-8")) == mod.expected()


# --- Resources y prompts: las tres primitivas de MCP ----------------------------------

def test_three_primitives_are_listed():
    async def go(c):
        return (await c.list_tools(), await c.list_resources(),
                await c.list_resource_templates(), await c.list_prompts())
    tools, res, templates, prompts = call(go)
    assert "show_warehouse_3d" in {t.name for t in tools.tools}
    assert "qoh://summary" in {str(r.uri) for r in res.resources}
    assert "qoh://sku/{sku}" in {t.uri_template for t in templates.resource_templates}
    assert "weekly_restock_report" in {p.name for p in prompts.prompts}


def read_json(uri):
    return json.loads(call(lambda c: c.read_resource(uri)).contents[0].text)


def test_summary_matches_tools():
    s = read_json("qoh://summary")
    rows = qoh._load()
    assert s["positions"] == len(rows) and s["skus"] == len({r["sku"] for r in rows})
    assert s["below_reorder"] == sum(r["ratio"] < 1 for r in qoh.list_low_stock(100)) == 3
    for w in s["warehouses"]:  # el valor agregado cuadra con get_stock, SKU a SKU
        value = sum(x["inventory_value"] for sku in {r["sku"] for r in rows}
                    for x in qoh.get_stock(sku, w["warehouse"]).get("warehouses", []))
        assert w["inventory_value"] == round(value, 2)
    assert s["inventory_value"] == round(sum(w["inventory_value"] for w in s["warehouses"]), 2)


def test_sku_resource_equals_tool():
    assert read_json("qoh://sku/CBL-1042") == qoh.get_stock("CBL-1042")
    assert read_json("qoh://sku/XYZ-9999")["found"] is False


def prompt_text(args):
    res = call(lambda c: c.get_prompt("weekly_restock_report", args))
    assert len(res.messages) == 1 and res.messages[0].role == "user"
    return res.messages[0].content.text


def test_prompt_only_names_existing_tools():
    tools = {t.name for t in call(lambda c: c.list_tools()).tools}
    for args in ({}, {"warehouse": "A"}):
        named = re.findall(r"[Ll]lama a (\w+)", prompt_text(args))
        assert named and set(named) <= tools


def test_prompt_scopes_warehouse():
    assert 'warehouse="B"' in prompt_text({"warehouse": "b"})
    assert "warehouse=" not in prompt_text({}) and "A y B" in prompt_text({})
    with pytest.raises(Exception):
        prompt_text({"warehouse": "C"})
