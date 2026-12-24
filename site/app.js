(() => {
  const money = (value) => `${value.toFixed(2)}%`;
  const formatDay = (day) => new Intl.DateTimeFormat("en", {month: "short", day: "numeric", timeZone: "UTC"}).format(new Date(`${day}T12:00:00Z`));
  const linePath = (points, x, y) => points.map((value, index) => `${index ? "L" : "M"}${x(index)},${y(value)}`).join(" ");
  const svgNode = (name, attrs = {}) => { const node = document.createElementNS("http://www.w3.org/2000/svg", name); Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value)); return node; };

  fetch("data/results.json")
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((payload) => {
      const authoritySelect = document.querySelector("#authority-select");
      const daySelect = document.querySelector("#day-select");
      const results = payload.authorities;
      results.forEach((result) => authoritySelect.add(new Option(`${result.display_name} (${result.authority})`, result.authority)));
      const average = (key) => results.reduce((sum, result) => sum + result[key], 0) / results.length;
      document.querySelector("#headline-model").textContent = money(average("model_mape"));
      document.querySelector("#headline-operator").textContent = money(average("operator_mape"));
      document.querySelector("#headline-win").textContent = money(average("win_rate"));
      document.querySelector("#headline-coverage").textContent = money(average("coverage_90"));
      document.querySelector("#headline-note").textContent = `Averages across the ${results.length} grid operators. The shaded area shows our low and high estimates. We aimed to include actual use 90% of the time.`;

      const selected = () => results.find((result) => result.authority === authoritySelect.value);
      const setDays = () => {
        const result = selected();
        daySelect.replaceChildren(...result.daily.map((row) => new Option(`${formatDay(row.day)}${row.event ? ` · ${row.event}` : ""}`, row.day)));
        draw(result, daySelect.value);
      };
      const draw = (result, day) => {
        const rows = result.series.filter((row) => row.day === day);
        const svg = document.querySelector("#forecast-chart");
        svg.replaceChildren();
        const W = svg.clientWidth || 960, H = svg.clientHeight || 480;
        svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
        const pad = {left: 84, right: 24, top: 14, bottom: 40};
        const width = W - pad.left - pad.right;
        const height = H - pad.top - pad.bottom;
        const values = rows.flatMap((row) => [row.demand, row.operator_forecast, row.prediction, row.lower, row.upper]);
        const min = Math.min(...values) * .98;
        const max = Math.max(...values) * 1.02;
        const x = (hour) => pad.left + (hour / 23) * width;
        const y = (value) => pad.top + (1 - (value - min) / (max - min || 1)) * height;
        [0, .25, .5, .75, 1].forEach((ratio) => { const line = svgNode("line", {x1: pad.left, x2: pad.left + width, y1: pad.top + ratio * height, y2: pad.top + ratio * height, class: "grid"}); svg.append(line); const label = svgNode("text", {x: 0, y: pad.top + ratio * height + 5}); label.textContent = `${Math.round(max - ratio * (max - min)).toLocaleString("en")} MW`; svg.append(label); });
        const hour = (row) => new Date(row.timestamp).getUTCHours();
        const segments = [];
        rows.forEach((row, i) => {
          if (!i || hour(row) !== hour(rows[i - 1]) + 1) segments.push([]);
          segments.at(-1).push(row);
        });
        segments.forEach((segment) => {
          const position = (i) => x(hour(segment[i]));
          const drawLine = (key, className) => svg.append(svgNode("path", {d: linePath(segment.map((row) => row[key]), position, y), fill: "none", class: className}));
          const edge = (key) => segment.map((row, i) => `${position(i)},${y(row[key])}`);
          svg.append(svgNode("polygon", {points: [...edge("upper"), ...edge("lower").reverse()].join(" "), class: "range"}));
          drawLine("operator_forecast", "operator"); drawLine("demand", "actual"); drawLine("prediction", "model");
        });
        [0, 6, 12, 18, 23].forEach((hour) => { const label = svgNode("text", {x: x(hour) - 18, y: H - 8}); label.textContent = `${String(hour).padStart(2, "0")}:00`; svg.append(label); });
        const daily = result.daily.find((row) => row.day === day);
        document.querySelector("#chart-status").textContent = `${result.authority} on ${formatDay(day)} (${rows.length} hours compared, UTC). Our forecast was off by ${money(daily.model_mape)}, the operator's by ${money(daily.operator_mape)}${daily.event ? ` (${daily.event})` : ""}.`;
        document.querySelector("#metric-authority").textContent = result.authority;
        const metrics = [["Our average error", money(result.model_mape)], ["Operator's own forecast error", money(result.operator_mape)], ["Error from using last week’s reading (168 hours earlier)", money(result.last_week_mape)], ["Estimated range for our average daily error (95% confidence)", `${money(result.model_ci_low)} to ${money(result.model_ci_high)}`], ["Days we beat the operator", money(result.win_rate)], ["Hours when actual use fell inside our forecast range (90% goal)", money(result.coverage_90)]];
        document.querySelector("#metric-body").replaceChildren(...metrics.map(([label, value]) => { const row = document.createElement("tr"); row.innerHTML = `<td>${label}</td><td>${value}</td>`; return row; }));
      };
      authoritySelect.addEventListener("change", setDays); daySelect.addEventListener("change", () => draw(selected(), daySelect.value)); setDays();
      window.addEventListener("resize", () => draw(selected(), daySelect.value));
    })
    .catch((error) => { document.querySelector("#headline-note").textContent = `The saved results could not load: ${error.message}`; });
})();
