// Las mismas 5 tools, el resumen y el prompt que qoh_app_server.py. test/parity.test.js comprueba que dan las mismas cifras.
const round = (x, d) => Math.round((x + Number.EPSILON) * 10 ** d) / 10 ** d;

export function parse(csv) {
  const [head, ...lines] = csv.trim().split(/\r?\n/).map((l) => l.split(","));
  return lines.map((cells) => {
    const r = Object.fromEntries(head.map((h, i) => [h, cells[i]]));
    for (const k of ["qty_physical", "qty_virtual", "reorder_point", "price"]) r[k] = Number(r[k]);
    return r;
  });
}

export function makeTools(rows) {
  const inWh = (warehouse) => (warehouse ? rows.filter((r) => r.warehouse === warehouse) : rows);
  return {
    show_warehouse_3d({ focus = "all", warehouse } = {}) {
      const src = inWh(warehouse);
      const items = src.map((r) => ({
        sku: r.sku, description: r.description, warehouse: r.warehouse,
        qty_physical: r.qty_physical, qty_virtual: r.qty_virtual, reorder_point: r.reorder_point, price: r.price,
        ratio: r.reorder_point ? round(r.qty_physical / r.reorder_point, 3) : 0,
        below_reorder: r.qty_physical < r.reorder_point,
        units_short: Math.max(r.reorder_point - r.qty_physical, 0),
      }));
      const low = items.filter((i) => i.below_reorder).sort((a, b) => a.ratio - b.ratio);
      const detail = low.map((i) => `${i.sku} (${i.warehouse}): ${i.qty_physical} de ${i.reorder_point}`).join("; ");
      return {
        summary: `${low.length} de ${items.length} posiciones por debajo del punto de reposición${low.length ? `: ${detail}` : ""}.`,
        updated_at: src.map((r) => r.updated_at).sort().at(-1) ?? "",
        focus, below_reorder_count: low.length, items,
      };
    },
    get_stock({ sku, warehouse }) {
      const id = sku.trim().toUpperCase(), found = inWh(warehouse).filter((r) => r.sku === id);
      if (!found.length) return { found: false, sku: id, error: "SKU no encontrado" };
      const warehouses = found.map(({ warehouse, qty_physical, qty_virtual, reorder_point, price, updated_at }) => ({
        warehouse, qty_physical, qty_virtual, reorder_point, price, updated_at, inventory_value: round(qty_physical * price, 2),
      }));
      const out = { found: true, sku: id, description: found[0].description, warehouses };
      if (warehouses.length > 1) out.total = {
        qty_physical: warehouses.reduce((s, w) => s + w.qty_physical, 0),
        inventory_value: round(warehouses.reduce((s, w) => s + w.inventory_value, 0), 2),
      };
      return out;
    },
    list_stock_discrepancies({ min_diff = 0, warehouse } = {}) {
      return { result: inWh(warehouse)
        .map(({ sku, warehouse, qty_physical, qty_virtual }) => ({ sku, warehouse, qty_physical, qty_virtual, diff: Math.abs(qty_physical - qty_virtual) }))
        .filter((r) => r.diff > min_diff).sort((a, b) => b.diff - a.diff) };
    },
    list_price_discrepancies() {
      const by = {};
      for (const r of rows) (by[r.sku] ??= {})[r.warehouse] = r.price;
      return { result: Object.entries(by).filter(([, p]) => p.A != null && p.B != null && p.A !== p.B)
        .map(([sku, p]) => ({ sku, price_A: p.A, price_B: p.B, diff: round(Math.abs(p.A - p.B), 2) }))
        .sort((a, b) => b.diff - a.diff) };
    },
    inventory_summary() {
      const warehouses = [...new Set(rows.map((r) => r.warehouse))].sort().map((wh) => {
        const rs = inWh(wh);
        return {
          warehouse: wh, positions: rs.length,
          qty_physical: rs.reduce((s, r) => s + r.qty_physical, 0),
          inventory_value: round(rs.reduce((s, r) => s + round(r.qty_physical * r.price, 2), 0), 2),
          below_reorder: rs.filter((r) => r.qty_physical < r.reorder_point).length,
        };
      });
      return {
        updated_at: rows.map((r) => r.updated_at).sort().at(-1) ?? "",
        skus: new Set(rows.map((r) => r.sku)).size, positions: rows.length,
        below_reorder: warehouses.reduce((s, w) => s + w.below_reorder, 0),
        inventory_value: round(warehouses.reduce((s, w) => s + w.inventory_value, 0), 2),
        warehouses,
      };
    },
    restock_prompt({ warehouse = "" } = {}) {
      const wh = (warehouse ?? "").trim().toUpperCase();
      if (!["", "A", "B"].includes(wh)) throw new Error('warehouse debe ser "A", "B" o vacío');
      const scope = wh ? `del almacén ${wh}` : "de los almacenes A y B";
      const args = wh ? `focus="low_stock", warehouse="${wh}"` : 'focus="low_stock"';
      return `Prepara el informe de reposición semanal ${scope}.\n`
        + `1. Llama a show_warehouse_3d con ${args} para obtener las posiciones bajo mínimos y mostrarlas.\n`
        + "2. Haz una tabla con: SKU, descripción, almacén, stock físico, punto de reposición y "
        + "unidades que faltan (units_short), de más urgente a menos (ratio ascendente).\n"
        + "3. Para cada SKU de la tabla, llama a get_stock sin almacén. Si el otro almacén tiene stock "
        + "físico por encima de su punto de reposición, propón un traspaso en vez de una compra.\n"
        + "4. Usa solo cifras devueltas por las tools: no calcules ni inventes ninguna. "
        + "Si no hay posiciones bajo mínimos, dilo en una frase.";
    },
    list_low_stock({ limit = 10 } = {}) {
      return { result: rows.filter((r) => r.reorder_point > 0)
        .map(({ sku, warehouse, qty_physical, reorder_point }) => ({ sku, warehouse, qty_physical, reorder_point, ratio: round(qty_physical / reorder_point, 3) }))
        .sort((a, b) => a.ratio - b.ratio).slice(0, limit) };
    },
  };
}
