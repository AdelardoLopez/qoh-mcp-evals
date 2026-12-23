// Versión pública de la MCP App en Cloudflare Workers: sin estado, solo lectura y solo datos sintéticos.
import { registerAppResource, registerAppTool, RESOURCE_MIME_TYPE } from "@modelcontextprotocol/ext-apps/server";
import { McpServer, ResourceTemplate } from "@modelcontextprotocol/sdk/server/mcp.js";
import { WebStandardStreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js";
import { z } from "zod";
import view from "../../app/warehouse-3d.html";
import csv from "../../data/qoh_snapshot_2026-10-22.csv";
import { makeTools, parse } from "./stock.js";

const VIEW = "ui://qoh/warehouse-3d.html";
const REPO = "https://github.com/AdelardoLopez/qoh-mcp-evals";
const MAX_BODY = 64 * 1024;
const tools = makeTools(parse(csv));
const wh = z.enum(["A", "B"]).optional().describe('Almacén "A" o "B"; sin valor, los dos');
const annotations = { readOnlyHint: true, openWorldHint: false };
const run = (name) => async (args) => {
  const data = tools[name](args);
  return { content: [{ type: "text", text: JSON.stringify(data) }], structuredContent: data };
};

function buildServer() {
  const s = new McpServer({ name: "qoh-stock-3d", version: "1.0.0" });
  registerAppTool(s, "show_warehouse_3d", {
    title: "Almacén 3D", annotations, _meta: { ui: { resourceUri: VIEW } },
    description: `Muestra el almacén en 3D, interactivo. Úsala cuando el usuario quiera VER el stock o pregunte qué está bajo mínimos. focus="low_stock" resalta solo lo que está por debajo del punto de reposición. 'ratio' = stock físico / punto de reposición (menor de 1: bajo mínimos); 'units_short' = unidades que faltan para llegar al punto de reposición. Datos sintéticos de demostración.`,
    inputSchema: { focus: z.enum(["all", "low_stock"]).default("all"), warehouse: wh },
  }, run("show_warehouse_3d"));
  s.registerTool("get_stock", {
    title: "Stock de un SKU", annotations,
    description: "Stock de UN SKU concreto (formato AAA-0000, ej. CBL-1042). Devuelve por almacén unidades físicas, virtuales, punto de reposición, precio y valor de inventario; sin 'warehouse', también el total ya sumado.",
    inputSchema: { sku: z.string().max(40), warehouse: wh },
  }, run("get_stock"));
  s.registerTool("list_stock_discrepancies", {
    title: "Diferencias físico/virtual", annotations,
    description: "SKUs cuyo stock físico y virtual difieren en MÁS de 'min_diff' unidades, de mayor a menor diferencia.",
    inputSchema: { min_diff: z.number().int().min(0).default(0), warehouse: wh },
  }, run("list_stock_discrepancies"));
  s.registerTool("list_price_discrepancies", {
    title: "Diferencias de precio", annotations,
    description: "SKUs con precio distinto entre el almacén A y el B, de mayor a menor diferencia.",
    inputSchema: {},
  }, run("list_price_discrepancies"));
  s.registerTool("list_low_stock", {
    title: "Stock más bajo", annotations,
    description: "Filas (SKU + almacén) con menos stock físico respecto a su punto de reposición, de más a menos urgente. 'ratio' menor de 1 significa por debajo del mínimo. Para verlo en pantalla, usa show_warehouse_3d.",
    inputSchema: { limit: z.number().int().min(1).max(100).default(10) },
  }, run("list_low_stock"));
  registerAppResource(s, "Almacén QoH 3D", VIEW, { description: "Vista interactiva de show_warehouse_3d" }, async () => ({
    contents: [{ uri: VIEW, mimeType: RESOURCE_MIME_TYPE, text: view, _meta: { ui: { prefersBorder: true } } }],
  }));
  const json = (uri, data) => ({ contents: [{ uri: uri.href, mimeType: "application/json", text: JSON.stringify(data) }] });
  s.registerResource("inventory_summary", "qoh://summary", {
    title: "Resumen del inventario", mimeType: "application/json",
    description: "Agregado por almacén: posiciones, unidades, valor y posiciones bajo mínimos.",
  }, async (uri) => json(uri, tools.inventory_summary()));
  s.registerResource("sku_stock", new ResourceTemplate("qoh://sku/{sku}", { list: undefined }), {
    title: "Stock de un SKU", mimeType: "application/json",
    description: "Misma salida que la tool get_stock, para adjuntarla como contexto.",
  }, async (uri, { sku }) => json(uri, tools.get_stock({ sku: String(sku).slice(0, 40) })));
  s.registerPrompt("weekly_restock_report", {
    title: "Informe de reposición semanal",
    description: 'Qué reponer esta semana. Argumento opcional: almacén "A" o "B".',
    argsSchema: { warehouse: wh },
  }, ({ warehouse }) => ({
    messages: [{ role: "user", content: { type: "text", text: tools.restock_prompt({ warehouse }) } }],
  }));
  return s;
}

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
  "Access-Control-Allow-Headers": "content-type, accept, mcp-protocol-version, mcp-session-id, mcp-method, mcp-name",
};
const fail = (status, message) => Response.json({ jsonrpc: "2.0", error: { code: -32000, message }, id: null }, { status, headers: CORS });

const page = (origin) => `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QoH 3D: a warehouse inside the chat</title>
<style>:root{color-scheme:light dark}body{font:17px/1.55 system-ui,sans-serif;max-width:38rem;margin:12vh auto 3rem;padding:0 20px}h1{font-size:1.7rem;line-height:1.2}code{font-size:.95em;overflow-wrap:anywhere;user-select:all}li{margin:.4em 0}</style>
<h1>A 3D warehouse inside the chat</h1>
<p>An MCP App: ask Claude what is running low and the stock appears in 3D in the conversation. All data is synthetic.</p>
<ol><li>In Claude, add a custom connector with this address:<br><code>${origin}/mcp</code></li>
<li>Turn it on in a new chat.</li><li>Ask: “Show me in 3D what is below its reorder point.”</li></ol>
<p><a href="${REPO}">Code and evals on GitHub</a></p></html>`;

export default {
  async fetch(req) {
    const url = new URL(req.url);
    if (url.pathname === "/" && req.method === "GET")
      return new Response(page(url.origin), { headers: { "content-type": "text/html; charset=utf-8" } });
    if (url.pathname !== "/mcp") return new Response("Not found", { status: 404 });
    if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    if (req.method !== "POST") return fail(405, "Method not allowed.");
    const body = await req.text();
    if (body.length > MAX_BODY) return fail(413, "Request too large.");
    // sin sesiones: servidor nuevo por petición
    const server = buildServer();
    const transport = new WebStandardStreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
    await server.connect(transport);
    const res = await transport.handleRequest(new Request(req.url, { method: "POST", headers: req.headers, body }));
    const headers = new Headers(res.headers);
    for (const [k, v] of Object.entries(CORS)) headers.set(k, v);
    return new Response(res.body, { status: res.status, headers });
  },
};
