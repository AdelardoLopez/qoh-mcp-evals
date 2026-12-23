// Empaqueta la vista en un único HTML sin peticiones externas (la CSP del host las bloquea).
import { build } from "esbuild";
import { readFileSync, writeFileSync } from "node:fs";

const { outputFiles } = await build({
  entryPoints: ["src/view.js"], bundle: true, minify: true, format: "esm",
  target: "es2022", write: false, legalComments: "none",
});
const js = outputFiles[0].text.replaceAll("</script", "<\\/script");
const html = readFileSync("src/view.html", "utf8").replace("/*BUNDLE*/", () => js);
writeFileSync("warehouse-3d.html", html);
console.log(`warehouse-3d.html ${(html.length / 1024).toFixed(0)} KB`);
