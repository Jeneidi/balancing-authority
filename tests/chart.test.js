const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {test} = require("node:test");
const {runInNewContext} = require("node:vm");

test("the chart leaves a gap where the operator published nothing", async () => {
  const day = "2026-07-02";
  const column = (base) => Array.from({length: 48}, (_, i) => base + i);
  const series = {start: "2026-07-01T05:00:00Z", hours_in_day: {"2026-07-01": 24, [day]: 24}};
  for (const key of ["actual", "operator", "combined", "own"]) series[key] = column(1000);
  for (const key of ["combined", "own"]) { series[`${key}_low`] = column(900); series[`${key}_high`] = column(1100); }
  series.operator[30] = null;
  series.combined = series.combined.map((value) => value * 1.1);
  const score = {combined: 1, own: 2, operator: 3, operator_fixed: 2, version_1: 5, last_week: 9, days_won: 70, coverage: 90};
  const payload = {names: {FPL: "Florida"}, series: {FPL: series}, left_out_of_headline: {}, test: {grids: {FPL: score}}};
  const nodes = {"#kind-select": {value: "combined", addEventListener() {}}};
  const element = () => ({
    children: [],
    append(child) { this.children.push(child); },
    add(option) { this.value = option.value; },
    replaceChildren(...items) { this.children = items; if (items.length) this.value = day; },
    setAttribute(key, value) { this[key] = value; },
    addEventListener() {},
  });
  runInNewContext(readFileSync("site/app.js", "utf8"), {
    fetch: async () => ({ok: true, json: () => payload}),
    document: {querySelector: (key) => nodes[key] ??= element(), createElementNS: element, createElement: element},
    window: element(), Intl, Date,
    Option: class { constructor(label, value) { this.value = value; } },
  });
  await new Promise(setImmediate);
  const chart = nodes["#forecast-chart"].children;
  assert.equal(chart.filter((node) => node.class === "operator").length, 2);
  assert.equal(chart.filter((node) => node.class === "actual").length, 1);
  assert.equal(chart.filter((node) => node.class === "range").length, 1);
  assert.match(nodes["#chart-status"].textContent, /off by 10\.00%/);
});
