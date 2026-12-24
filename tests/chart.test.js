const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {test} = require("node:test");
const {runInNewContext} = require("node:vm");

test("missing hours leave gaps at the correct UTC times", async () => {
  const result = require("../site/data/results.json").authorities[0];
  const day = "2026-03-08"; // FPL has no operator forecast at 08:00 UTC.
  const nodes = {};
  const element = () => ({
    children: [],
    append(child) { this.children.push(child); },
    add(option) { this.value = option.value; },
    replaceChildren() { this.value = day; },
    setAttribute(key, value) { this[key] = value; },
    addEventListener() {},
  });
  runInNewContext(readFileSync("site/app.js", "utf8"), {
    fetch: async () => ({ok: true, json: () => ({authorities: [result]})}),
    document: {
      querySelector: key => nodes[key] ??= element(),
      createElementNS: element, createElement: element,
    },
    window: element(),
    Option: class { constructor(label, value) { this.value = value; } },
  });
  await new Promise(setImmediate);
  const chart = nodes["#forecast-chart"].children;
  assert.equal(chart.filter(node => node.class === "range").length, 2);
  assert.match(nodes["#chart-status"].textContent, /23.*UTC/);
  assert.equal(chart.find(node => node.textContent === "23:00").x, 960 - 24 - 18);
});
