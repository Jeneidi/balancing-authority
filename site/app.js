(() => {
  const percent = (value) => `${value.toFixed(2)}%`;
  const formatDay = (day) => new Intl.DateTimeFormat("en", {weekday: "short", month: "short", day: "numeric", timeZone: "UTC"}).format(new Date(`${day}T12:00:00Z`));
  const svgNode = (name, attrs = {}) => { const node = document.createElementNS("http://www.w3.org/2000/svg", name); Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value)); return node; };
  const $ = (id) => document.querySelector(id);

  fetch("data/results.json")
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((payload) => {
      const gridSelect = $("#authority-select"), daySelect = $("#day-select"), kindSelect = $("#kind-select");
      Object.keys(payload.series).forEach((grid) => gridSelect.add(new Option(`${payload.names[grid]} (${grid})`, grid)));

      // Hours of one local day, with the position of the day in the saved columns.
      const hoursOf = (series, day) => {
        let first = 0;
        for (const [name, count] of Object.entries(series.hours_in_day)) {
          if (name === day) return Array.from({length: count}, (_, i) => first + i);
          first += count;
        }
        return [];
      };
      const averageMiss = (series, key, rows) => {
        const both = rows.filter((i) => series[key][i] !== null && series.actual[i]);
        return both.length ? both.reduce((sum, i) => sum + Math.abs(series[key][i] / series.actual[i] - 1), 0) / both.length * 100 : null;
      };

      const draw = () => {
        const grid = gridSelect.value, day = daySelect.value, kind = kindSelect.value;
        const series = payload.series[grid], score = payload.test.grids[grid], rows = hoursOf(series, day);
        const svg = $("#forecast-chart");
        svg.replaceChildren();
        const W = svg.clientWidth || 960, H = svg.clientHeight || 480;
        svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
        const pad = {left: 92, right: 24, top: 14, bottom: 40};
        const width = W - pad.left - pad.right, height = H - pad.top - pad.bottom;
        const keys = ["actual", "operator", kind, `${kind}_low`, `${kind}_high`];
        const values = rows.flatMap((i) => keys.map((key) => series[key][i])).filter((value) => value !== null);
        const min = Math.min(...values) * .98, max = Math.max(...values) * 1.02;
        const x = (hour) => pad.left + (hour / (rows.length - 1)) * width;
        const y = (value) => pad.top + (1 - (value - min) / (max - min || 1)) * height;
        [0, .25, .5, .75, 1].forEach((ratio) => {
          svg.append(svgNode("line", {x1: pad.left, x2: pad.left + width, y1: pad.top + ratio * height, y2: pad.top + ratio * height, class: "grid"}));
          const label = svgNode("text", {x: 0, y: pad.top + ratio * height + 5});
          label.textContent = `${Math.round(max - ratio * (max - min)).toLocaleString("en")} MW`;
          svg.append(label);
        });
        // A missing number leaves a gap instead of a made-up line.
        const pieces = (key) => rows.reduce((parts, i, hour) => {
          if (series[key][i] === null) parts.push([]); else parts.at(-1).push([x(hour), y(series[key][i])]);
          return parts;
        }, [[]]).filter((part) => part.length);
        const low = pieces(`${kind}_low`), high = pieces(`${kind}_high`);
        high.forEach((part, n) => svg.append(svgNode("polygon", {points: [...part, ...[...low[n]].reverse()].join(" "), class: "range"})));
        const line = (key, name) => pieces(key).forEach((part) => svg.append(svgNode("path", {d: part.map((point, n) => `${n ? "L" : "M"}${point}`).join(" "), fill: "none", class: name})));
        line("operator", "operator"); line("actual", "actual"); line(kind, "model");
        [0, 6, 12, 18, 23].forEach((hour) => {
          const label = svgNode("text", {x: x(hour) - 18, y: H - 8});
          label.textContent = `${String(hour).padStart(2, "0")}:00`;
          svg.append(label);
        });
        const ours = averageMiss(series, kind, rows), theirs = averageMiss(series, "operator", rows);
        $("#chart-status").textContent = `${formatDay(day)}, ${payload.names[grid]}. Our forecast was off by ${percent(ours)}. ` +
          (theirs === null ? "The operator published no forecast." : `The operator's was off by ${percent(theirs)}.`);
        $("#grid-note").textContent = payload.left_out_of_headline[grid] ? `Not in the headline. ${payload.left_out_of_headline[grid]}` : "";
        $("#metric-authority").textContent = grid;
        const metrics = [
          ["Our error, using the operator's forecast", percent(score.combined)],
          ["Our error, without it", percent(score.own)],
          ["Operator's published forecast", percent(score.operator)],
          ["Operator's forecast with its usual error removed", percent(score.operator_fixed)],
          ["The first version of this project", percent(score.version_1)],
          ["Copying last week", percent(score.last_week)],
          ["Days we were closer than the operator", `${score.days_won.toFixed(0)}%`],
          ["Hours inside our low and high estimates (goal 90%)", `${score.coverage.toFixed(1)}%`],
        ];
        $("#metric-body").replaceChildren(...metrics.map((cells) => {
          const row = document.createElement("tr");
          cells.forEach((text) => { const cell = document.createElement("td"); cell.textContent = text; row.append(cell); });
          return row;
        }));
      };
      const setDays = () => {
        const chosen = daySelect.value, days = Object.keys(payload.series[gridSelect.value].hours_in_day);
        daySelect.replaceChildren(...days.map((day) => new Option(formatDay(day), day)));
        if (days.includes(chosen)) daySelect.value = chosen;
        draw();
      };
      gridSelect.addEventListener("change", setDays);
      [daySelect, kindSelect].forEach((select) => select.addEventListener("change", draw));
      window.addEventListener("resize", draw);
      setDays();
    })
    .catch((error) => { $("#chart-status").textContent = `The saved results could not load: ${error.message}`; });
})();
