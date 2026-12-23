import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { makeTools, parse } from "../src/stock.js";

const read = (p) => readFileSync(new URL(p, import.meta.url), "utf8");
const tools = makeTools(parse(read("../../data/qoh_snapshot_2026-10-22.csv")));

for (const { tool, args, expected } of JSON.parse(read("./expected.json")))
  test(`${tool} ${JSON.stringify(args)} = Python`, () => assert.deepEqual(tools[tool](args), expected));
