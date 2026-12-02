// Project history is served by the local Python process, never by browser storage.
(() => {
  const picker = document.querySelector("#project-selector");
  const detail = document.querySelector("#project-detail");
  const timeline = document.querySelector("#project-timeline");
  const context = document.querySelector("#project-context");
  const message = document.querySelector("#project-message");
  const comparison = document.querySelector("#project-comparison");
  const compareButton = document.querySelector("#compare-project-versions");
  const createForm = document.querySelector("#create-project-form");
  const importForm = document.querySelector("#import-project-form");
  const exportButton = document.querySelector("#export-project-backup");
  const historyInput = document.querySelector("#project-history-files");
  const historyOrder = document.querySelector("#project-history-order");
  const versionForm = document.querySelector("#add-version-form");
  const newModelInput = document.querySelector("#project-new-models");
  const newModelOrder = document.querySelector("#project-new-model-order");
  let selected = null;
  let historicalFiles = [];
  let newModelFiles = [];

  async function request(url, options) {
    const response = await fetch(url, options);
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || `Request failed (HTTP ${response.status}).`);
    return body;
  }

  function node(tag, className, value) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (value !== undefined) item.textContent = value;
    return item;
  }

  function metric(version, task) {
    const result = task === "regression" ? version.metrics.mae : version.metrics.accuracy * 100;
    return task === "regression" ? `MAE ${result.toFixed(3)}` : `Accuracy ${result.toFixed(1)}%`;
  }

  function timelineSummary(report) {
    const project = report.project;
    const versions = project.versions;
    const latest = versions.at(-1);
    const baseline = versions.find((version) => version.number === Number(project.baseline_version)) || versions[0];
    const lines = [
      `${project.name} — model version timeline`,
      `Task: ${project.task}`,
      `Fixed labelled samples: ${project.sample_count}`,
      `Dataset: ${project.dataset.filename}`,
      `Saved baseline: V${baseline.number} · ${baseline.filename}`,
      `Latest version: V${latest.number} · ${latest.filename}`,
      "",
      "Saved versions (upload order)",
      ...versions.map((version) => `V${version.number} · ${version.filename} · ${metric(version, project.task)} · ${version.created_at}${version.note ? ` · Note: ${version.note}` : ""}`),
      "",
      `Latest V${latest.number} compared with each earlier version on the same samples`,
    ];
    report.comparisons.forEach((item) => {
      if (project.task === "classification") {
        const delta = item.accuracy_change * 100;
        lines.push(`V${item.against_version} → V${latest.number}: accuracy ${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp; ${item.improved} wrong → correct; ${item.regressed} correct → wrong`);
      } else {
        lines.push(`V${item.against_version} → V${latest.number}: MAE change ${item.mae_change > 0 ? "+" : ""}${item.mae_change.toFixed(3)} (negative is better)`);
      }
    });
    lines.push("", "Changes between consecutive saved versions");
    report.adjacent_changes.forEach((item) => {
      if (project.task === "classification") {
        const delta = item.accuracy_change * 100;
        lines.push(`V${item.against_version} → V${item.target_version}: accuracy ${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp; ${item.improved} wrong → correct; ${item.regressed} correct → wrong`);
      } else {
        lines.push(`V${item.against_version} → V${item.target_version}: MAE change ${item.mae_change > 0 ? "+" : ""}${item.mae_change.toFixed(3)}; ${item.improved} lower-error samples; ${item.regressed} higher-error samples`);
      }
    });
    if (project.task === "classification") {
      lines.push("", `Class accuracy: saved baseline V${baseline.number} → latest V${latest.number}`);
      Object.entries(report.class_trends).forEach(([label, points]) => {
        const before = points.find((point) => point.version === baseline.number);
        const after = points.find((point) => point.version === latest.number);
        if (!before || !after) return;
        const delta = (after.accuracy - before.accuracy) * 100;
        lines.push(`${label} (${before.count} samples): ${(before.accuracy * 100).toFixed(1)}% → ${(after.accuracy * 100).toFixed(1)}% (${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp)`);
      });
    }
    lines.push("", "These are descriptive results on the saved labelled samples, not a significance test.");
    return lines.join("\n") + "\n";
  }

  function downloadTimelineSummary(report) {
    const blob = new Blob([timelineSummary(report)], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = node("a");
    link.href = url;
    link.download = `project-${report.project.id.slice(0, 8)}-timeline.txt`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  function renderExplanationTimeline(container, result) {
    container.replaceChildren();
    if (!result.available) {
      container.append(node("p", "table-note", result.reason));
      return;
    }
    container.append(node("p", "table-note", result.note));
    const versions = result.project.versions;
    const picker = node("label", "project-class-picker", "Explanation method");
    const select = node("select");
    [["tree_shap", "Tree SHAP"], ["lime", "LIME"]].forEach(([value, label]) => {
      const option = node("option", "", label);
      option.value = value;
      select.append(option);
    });
    picker.append(select);
    container.append(picker);
    const body = node("div", "");
    container.append(body);
    const draw = () => {
      body.replaceChildren();
      const method = select.value;
      const available = versions.filter((version) => version.explanations?.[method]?.available);
      if (!available.length) {
        body.append(node("p", "table-note", versions[0].explanations?.[method]?.note || "This method is unavailable for these models."));
        return;
      }
      const missing = versions.filter((version) => !version.explanations?.[method]?.available);
      if (missing.length) body.append(node("p", "table-note", `Unavailable for ${missing.map((version) => `V${version.number}`).join(", ")}: ${missing[0].explanations[method].note}`));
      const baseline = versions.find((version) => version.number === Number(result.project.baseline_version)) || versions[0];
      const baselineFeatures = baseline.explanations[method]?.available ? baseline.explanations[method].features : [];
      const latestFeatures = versions.at(-1).explanations[method]?.available ? versions.at(-1).explanations[method].features : [];
      const summary = node("section", "project-explanation-summary");
      summary.append(node("h4", "", `Compared with saved baseline V${result.baseline_version}`));
      summary.append(node("p", "table-note", "Spearman correlation compares all feature ranks within the selected method: 1 means identical ordering, 0 means no rank association, and −1 means reversed ordering. Tied importances share ranks. Top-feature overlap counts shared nonzero features among each model's top five. These are descriptive comparisons, not a calibrated regression verdict."));
      const summaryTable = node("table", "comparison-table");
      const summaryHead = node("tr");
      ["Version", "Accuracy change", "Rank correlation", "Top features shared"].forEach((label) => summaryHead.append(node("th", "", label)));
      summaryTable.append(summaryHead);
      (result.comparisons?.[method] || []).forEach((entry) => {
        const row = node("tr");
        const version = versions.find((item) => item.number === entry.version);
        const delta = entry.accuracy_change * 100;
        row.append(node("td", "", `V${entry.version} · ${version.filename}`));
        row.append(node("td", delta > 0 ? "project-gain" : delta < 0 ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp`));
        const correlation = entry.rank_correlation === null || entry.rank_correlation === undefined ? "—" : entry.rank_correlation.toFixed(2);
        const overlap = entry.top_feature_overlap === null || entry.top_feature_overlap === undefined ? "—" : `${entry.top_feature_overlap}/${entry.top_feature_total}`;
        const correlationCell = node("td", "", correlation);
        const overlapCell = node("td", "", overlap);
        if (!entry.available) {
          correlationCell.title = entry.reason;
          overlapCell.title = entry.reason;
        }
        row.append(correlationCell, overlapCell);
        summaryTable.append(row);
      });
      const summaryScroll = node("div", "table-scroll");
      summaryScroll.append(summaryTable);
      summary.append(summaryScroll);
      body.append(summary);
      const featured = [...new Set([...baselineFeatures.slice(0, 5), ...latestFeatures.slice(0, 5)].map((item) => item.feature))];
      if (!featured.length) featured.push(...available[0].explanations[method].features.slice(0, 5).map((item) => item.feature));
      const table = node("table", "comparison-table");
      const head = node("tr");
      ["Feature", ...versions.map((version) => `V${version.number} rank`)].forEach((label) => head.append(node("th", "", label)));
      table.append(head);
      featured.forEach((feature) => {
        const row = node("tr");
        row.append(node("th", "", feature));
        versions.forEach((version) => {
          const features = version.explanations?.[method]?.available ? version.explanations[method].features : [];
          const index = features.findIndex((item) => item.feature === feature);
          row.append(node("td", "", index < 0 ? "—" : String(index + 1)));
        });
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      body.append(node("p", "table-note", `Feature ranks from saved baseline V${baseline.number} and latest V${versions.at(-1).number}; 1 means most influential within this method. A changed rank shows a changed explanation, not necessarily a changed prediction.`), scroll);
    };
    select.addEventListener("change", draw);
    draw();
  }

  function svgNode(tag, attributes = {}, value) {
    const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([name, entry]) => item.setAttribute(name, String(entry)));
    if (value !== undefined) item.textContent = value;
    return item;
  }

  function renderTrendLine(versions, values, { label, unit, higherIsBetter }) {
    const width = Math.max(720, versions.length * 58);
    const height = 230;
    const left = 64, right = width - 24, top = 24, bottom = height - 43;
    const minimum = Math.min(...values), maximum = Math.max(...values);
    const padding = Math.max((maximum - minimum) * .25, unit === "%" ? 2 : Math.max(maximum * .05, .01));
    const low = Math.max(0, minimum - padding);
    const high = unit === "%" ? Math.min(100, maximum + padding) : maximum + padding;
    const span = high > low ? high - low : 1;
    const x = (index) => left + (index * (right - left)) / (versions.length - 1);
    const y = (value) => bottom - ((value - low) / span) * (bottom - top);
    const format = (value) => `${value.toFixed(unit === "%" ? 1 : 3)}${unit}`;
    const wrapper = node("div", "project-line-chart");
    wrapper.append(node("h4", "", `${label} by saved version · ${higherIsBetter ? "higher" : "lower"} is better`));
    const scroll = node("div", "project-line-scroll");
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img", "aria-label": `${label} from ${versions.map((version, index) => `V${version.number} ${format(values[index])}`).join(", ")}` });
    for (let tick = 0; tick <= 4; tick++) {
      const value = low + (span * tick) / 4;
      const position = y(value);
      svg.append(svgNode("line", { x1: left, y1: position, x2: right, y2: position, class: "project-line-grid" }));
      svg.append(svgNode("text", { x: left - 9, y: position + 4, "text-anchor": "end", class: "project-line-label" }, format(value)));
    }
    const points = values.map((value, index) => `${x(index)},${y(value)}`).join(" ");
    svg.append(svgNode("polyline", { points, class: "project-line-path" }));
    versions.forEach((version, index) => {
      const circle = svgNode("circle", { cx: x(index), cy: y(values[index]), r: 6, class: index === versions.length - 1 ? "project-line-point project-line-latest" : "project-line-point" });
      circle.append(svgNode("title", {}, `V${version.number} ${version.filename}: ${format(values[index])}`));
      svg.append(circle);
      svg.append(svgNode("text", { x: x(index), y: height - 14, "text-anchor": "middle", class: "project-line-label" }, `V${version.number}`));
    });
    scroll.append(svg);
    wrapper.append(scroll);
    return wrapper;
  }

  function renderFileOrder(files, container, startNumber) {
    container.replaceChildren();
    files.forEach((file, index) => {
      const row = node("div", "project-history-row");
      row.append(node("strong", "", `V${index + startNumber}`), node("span", "", file.name));
      for (const [label, direction] of [["↑", -1], ["↓", 1]]) {
        const button = node("button", "secondary-action", label);
        button.type = "button";
        button.setAttribute("aria-label", `Move ${file.name} ${direction < 0 ? "earlier" : "later"}`);
        button.disabled = index + direction < 0 || index + direction >= files.length;
        button.addEventListener("click", () => {
          [files[index], files[index + direction]] = [files[index + direction], files[index]];
          renderFileOrder(files, container, startNumber);
        });
        row.append(button);
      }
      container.append(row);
    });
  }

  historyInput.addEventListener("change", () => {
    historicalFiles = Array.from(historyInput.files).sort((left, right) => left.name.localeCompare(right.name, undefined, { numeric: true }));
    renderFileOrder(historicalFiles, historyOrder, 2);
  });
  newModelInput.addEventListener("change", () => {
    newModelFiles = Array.from(newModelInput.files).sort((left, right) => left.name.localeCompare(right.name, undefined, { numeric: true }));
    renderFileOrder(newModelFiles, newModelOrder, (selected?.versions.length || 0) + 1);
  });

  function renderProject(project) {
    if (selected?.id !== project.id) {
      versionForm.reset();
      newModelFiles = [];
    }
    selected = project;
    renderFileOrder(newModelFiles, newModelOrder, project.versions.length + 1);
    detail.hidden = false;
    comparison.hidden = true;
    comparison.replaceChildren();
    context.textContent = `${project.name} · ${project.task} · ${project.sample_count} fixed test samples · ${project.versions.length} saved version${project.versions.length === 1 ? "" : "s"}`;
    timeline.replaceChildren();
    for (const version of project.versions) {
      const card = node("article", "project-version");
      card.append(node("strong", "", `V${version.number} · ${version.filename}`));
      if (version.number === (project.baseline_version || 1)) card.append(node("span", "project-baseline-badge", "Saved baseline"));
      card.append(node("span", "", new Date(version.created_at).toLocaleString()));
      card.append(node("b", "", metric(version, project.task)));
      const noteText = node("p", "project-version-note", version.note || "");
      noteText.hidden = !version.note;
      const noteEditor = node("details", "project-note-editor");
      noteEditor.append(node("summary", "", version.note ? "Edit version note" : "Add version note"));
      const noteForm = node("form", "project-note-form");
      const noteInput = node("input", "");
      noteInput.type = "text";
      noteInput.maxLength = 240;
      noteInput.value = version.note || "";
      noteInput.setAttribute("aria-label", `Note for V${version.number}`);
      noteInput.placeholder = "What changed in this version?";
      const saveNote = node("button", "secondary-action", "Save note");
      saveNote.type = "submit";
      const noteStatus = node("span", "project-note-status");
      noteStatus.setAttribute("role", "status");
      noteForm.append(noteInput, saveNote, noteStatus);
      noteForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        saveNote.disabled = true;
        noteStatus.textContent = "Saving…";
        try {
          const form = new FormData();
          form.append("version", String(version.number));
          form.append("note", noteInput.value);
          const updated = await request(`/api/projects/${project.id}/note`, { method: "POST", body: form });
          version.note = updated.versions[version.number - 1].note;
          if (selected?.id === project.id) {
            noteText.textContent = version.note;
            noteText.hidden = !version.note;
            noteEditor.firstChild.textContent = version.note ? "Edit version note" : "Add version note";
            noteStatus.textContent = "Saved";
            noteEditor.open = false;
          }
        } catch (error) { noteStatus.textContent = error.message; }
        finally { saveNote.disabled = false; }
      });
      noteEditor.append(noteForm);
      card.append(noteText, noteEditor);
      timeline.append(card);
    }
    compareButton.disabled = project.versions.length < 2;
  }

  async function refresh(preferred) {
    const { projects } = await request("/api/projects");
    const wanted = preferred || picker.value;
    picker.replaceChildren(node("option", "", "Choose a project"));
    picker.firstChild.value = "";
    for (const project of projects) {
      const option = node("option", "", `${project.name} (${project.versions.length} versions)`);
      option.value = project.id;
      picker.append(option);
    }
    picker.value = projects.some((project) => project.id === wanted) ? wanted : "";
    if (picker.value) renderProject(projects.find((project) => project.id === picker.value));
    else { selected = null; detail.hidden = true; }
  }

  function renderReviewQueue(container, queue, project) {
    container.replaceChildren();
    if (!queue) {
      container.append(node("p", "table-note", "Add a later classification version to inspect review cases."));
      return;
    }
    container.append(node("p", "table-note", `Saved baseline V${queue.baseline_version} → latest V${queue.target_version}; all counts use the same ${project.sample_count} labelled samples. This is a descriptive review queue.`));
    const tiles = node("div", "project-review-tiles");
    [
      ["New errors", queue.counts.regressed, "Baseline correct, latest wrong", "project-loss"],
      ["Returned errors", queue.counts.relapsed, "Wrong at baseline and latest, correct in between", "project-loss"],
      ["Always wrong", queue.counts.persistent_wrong, "Every saved version wrong", "project-loss"],
      ["Fixed errors", queue.counts.improved, "Baseline wrong, latest correct", "project-gain"],
    ].forEach(([label, value, explanation, tone]) => {
      const tile = node("div", "project-review-tile");
      tile.append(node("strong", tone, String(value)), node("span", "", label), node("small", "", explanation));
      tiles.append(tile);
    });
    container.append(tiles);
    const classRows = queue.classes.filter((item) => item.regressed || item.latest_wrong).slice(0, 10);
    if (classRows.length) {
      container.append(node("h5", "", "Classes to check first"));
      const classTable = node("table", "comparison-table");
      const head = node("tr");
      ["Actual class", "New errors", "Latest errors", "Fixed errors", "Samples"].forEach((label) => head.append(node("th", "", label)));
      classTable.append(head);
      classRows.forEach((item) => {
        const row = node("tr");
        [item.label, item.regressed, item.latest_wrong, item.improved, item.total].forEach((value) => row.append(node("td", "", String(value))));
        classTable.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(classTable);
      container.append(scroll);
    }
    container.append(node("p", "table-note", `Showing up to 8 examples per review reason (${queue.examples.length} of ${queue.total} flagged samples). Download the CSV for every flagged row.`));
    if (queue.examples.length) {
      const table = node("table", "comparison-table");
      const head = node("tr");
      ["Review reason", "Sample", "Actual", `V${queue.baseline_version} prediction`, `V${queue.target_version} prediction`, "Earlier correct versions"].forEach((label) => head.append(node("th", "", label)));
      table.append(head);
      queue.examples.forEach((item) => {
        const row = node("tr");
        const reason = { regressed: "New error", relapsed: "Returned error", persistent_wrong: "Always wrong", improved: "Fixed error" }[item.category];
        [reason, item.sample_id, item.actual, item.baseline_prediction, item.latest_prediction, item.earlier_correct_versions.map((number) => `V${number}`).join(", ") || "—"].forEach((value) => row.append(node("td", "", String(value))));
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      container.append(scroll);
    }
    const download = node("a", "secondary-action", "Download all review cases (CSV)");
    download.href = `/api/projects/${encodeURIComponent(project.id)}/review.csv`;
    download.setAttribute("download", `project-${project.id.slice(0, 8)}-review.csv`);
    container.append(download);
  }

  function renderComparison(report) {
    const project = report.project;
    const versions = project.versions;
    comparison.replaceChildren();
    comparison.append(node("h3", "", `${project.name}: V1–V${versions.length} comparison`));
    comparison.append(node("p", "table-note", "All versions were evaluated on this project's same saved labelled samples."));
    const values = versions.map((version) => project.task === "regression" ? version.metrics.mae : version.metrics.accuracy * 100);
    comparison.append(renderTrendLine(versions, values, {
      label: project.task === "regression" ? "MAE" : "Accuracy",
      unit: project.task === "regression" ? "" : "%",
      higherIsBetter: project.task === "classification",
    }));
    const downloadSummary = node("button", "secondary-action project-export-action", "Download timeline summary");
    downloadSummary.type = "button";
    downloadSummary.addEventListener("click", () => downloadTimelineSummary({
      ...report, project: selected?.id === project.id ? selected : report.project,
    }));
    comparison.append(downloadSummary);
    const pairBox = node("div", "project-pair-results");
    pairBox.append(node("h4", "", `V${report.target_version} versus earlier versions`));
    const pairDetail = node("div", "project-pair-detail");
    const pairPicker = node("div", "project-pair-picker");
    const earlierLabel = node("label", "", "Earlier version");
    const earlierSelect = node("select", "");
    const laterLabel = node("label", "", "Later version");
    const laterSelect = node("select", "");
    versions.slice(0, -1).forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      earlierSelect.append(option);
    });
    versions.slice(1).forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      laterSelect.append(option);
    });
    const savedBaseline = () => versions.find((version) => version.number === Number(project.baseline_version)) || versions[0];
    earlierSelect.value = String(savedBaseline().number);
    laterSelect.value = String(versions.at(-1).number);
    const syncLaterVersion = () => {
      const earlier = Number(earlierSelect.value);
      Array.from(laterSelect.options).forEach((option) => { option.disabled = Number(option.value) <= earlier; });
      if (Number(laterSelect.value) <= earlier) laterSelect.value = String(earlier + 1);
    };
    earlierSelect.addEventListener("change", syncLaterVersion);
    syncLaterVersion();
    earlierLabel.append(earlierSelect);
    laterLabel.append(laterSelect);
    const inspectPair = node("button", "secondary-action", "Inspect selected pair");
    inspectPair.type = "button";
    const inspectSavedPair = (earlier, later, action) => {
      earlierSelect.value = String(earlier);
      laterSelect.value = String(later);
      syncLaterVersion();
      return loadPairDetail(pairDetail, project.id, earlier, later, {}, action);
    };
    inspectPair.addEventListener("click", () => inspectSavedPair(
      Number(earlierSelect.value), Number(laterSelect.value), inspectPair,
    ));
    pairPicker.append(earlierLabel, laterLabel, inspectPair);
    const baselineSummary = node("div", "project-baseline-summary");
    const drawSavedBaselineSummary = () => {
      const baseline = savedBaseline();
      const latest = versions.at(-1);
      const result = report.comparisons.find((item) => item.against_version === baseline.number);
      baselineSummary.replaceChildren(node("h4", "", `Saved baseline V${baseline.number} → latest V${latest.number}`));
      if (project.task === "classification") {
        const change = (latest.metrics.accuracy - baseline.metrics.accuracy) * 100;
        baselineSummary.append(node("p", "", `Accuracy ${(baseline.metrics.accuracy * 100).toFixed(1)}% → ${(latest.metrics.accuracy * 100).toFixed(1)}% (${change > 0 ? "+" : ""}${change.toFixed(1)} pp). ${result.improved} wrong → correct; ${result.regressed} correct → wrong.`));
      } else {
        const change = latest.metrics.mae - baseline.metrics.mae;
        baselineSummary.append(node("p", "", `MAE ${baseline.metrics.mae.toFixed(3)} → ${latest.metrics.mae.toFixed(3)} (${change > 0 ? "+" : ""}${change.toFixed(3)}; lower is better).`));
      }
      const action = node("button", "secondary-action", "Inspect saved baseline and latest");
      action.type = "button";
      action.addEventListener("click", () => inspectSavedPair(baseline.number, latest.number, action));
      baselineSummary.append(action);
    };
    drawSavedBaselineSummary();
    pairBox.append(baselineSummary, node("p", "table-note", "Choose any earlier and later saved versions for a detailed comparison."), pairPicker);
    const pairChart = node("div", "project-pair-chart");
    pairChart.append(node("p", "table-note", project.task === "classification"
      ? `Latest V${report.target_version} versus each earlier version · accuracy change in percentage points; bars show changed sample counts on one shared scale.`
      : `Latest V${report.target_version} versus each earlier version · negative MAE change means the latest model improved; bars use one shared scale.`));
    const scale = project.task === "classification"
      ? Math.max(1, ...report.comparisons.flatMap((item) => [item.improved, item.regressed]))
      : Math.max(1e-12, ...report.comparisons.map((item) => Math.abs(item.mae_change)));
    const bar = (label, value, displayValue, tone, barScale = scale) => {
      const line = node("div", "project-pair-bar-line");
      const track = node("span", "project-pair-bar-track");
      const fill = node("span", `project-pair-bar-fill ${tone}`);
      fill.style.width = `${Math.max(0, Math.min(100, value / barScale * 100))}%`;
      track.setAttribute("aria-hidden", "true");
      track.append(fill);
      line.append(node("span", "project-pair-bar-label", label), track, node("strong", "project-pair-bar-value", displayValue));
      return line;
    };
    report.comparisons.forEach((item) => {
      const row = node("div", "project-pair-row");
      const version = versions.find((entry) => entry.number === item.against_version);
      const heading = node("div", "project-pair-row-heading");
      heading.append(node("strong", "", `V${item.against_version} → V${report.target_version}`));
      if (version) heading.append(node("span", "project-pair-filename", version.filename));
      row.append(heading);
      if (project.task === "classification") {
        const delta = item.accuracy_change * 100;
        row.append(node("strong", `project-pair-change ${delta > 0 ? "project-gain" : delta < 0 ? "project-loss" : ""}`, `${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp accuracy`));
        const bars = node("div", "project-pair-bars");
        bars.append(bar("Wrong → correct", item.improved, String(item.improved), "project-pair-improved"));
        bars.append(bar("Correct → wrong", item.regressed, String(item.regressed), "project-pair-regressed"));
        row.append(bars);
      } else {
        const delta = item.mae_change;
        row.append(node("strong", `project-pair-change ${delta < 0 ? "project-gain" : delta > 0 ? "project-loss" : ""}`, `${delta > 0 ? "+" : ""}${delta.toFixed(3)} MAE`));
        const bars = node("div", "project-pair-bars");
        bars.append(bar(delta < 0 ? "Improved" : delta > 0 ? "Worsened" : "No change", Math.abs(delta), Math.abs(delta).toFixed(3), delta < 0 ? "project-pair-improved" : "project-pair-regressed"));
        row.append(bars);
      }
      const action = node("button", "secondary-action", `Inspect V${item.against_version}`);
      action.type = "button";
      action.addEventListener("click", () => inspectSavedPair(item.against_version, report.target_version, action));
      row.append(action);
      pairChart.append(row);
    });
    pairBox.append(pairChart, pairDetail);
    comparison.append(pairBox);
    const reviewPanel = project.task === "classification" ? node("details", "project-baseline-panel project-review-panel") : null;
    const reviewBody = node("div", "");
    if (reviewPanel) {
      reviewPanel.append(node("summary", "", "Review cases across saved versions"), reviewBody);
      renderReviewQueue(reviewBody, report.review_queue, project);
      comparison.append(reviewPanel);
    }
    const stepwise = node("details", "project-baseline-panel project-stepwise-panel");
    stepwise.append(node("summary", "", `Step-by-step changes between versions (${report.adjacent_changes.length})`));
    stepwise.append(node("p", "table-note", "Each row compares a saved version with the one uploaded immediately before it. Bars count samples on one shared scale; open a pair to inspect the exact cases."));
    const stepScale = Math.max(1, ...report.adjacent_changes.flatMap((item) => [item.improved, item.regressed]));
    const stepChart = node("div", "project-pair-chart");
    report.adjacent_changes.forEach((item) => {
      const row = node("div", "project-pair-row");
      const version = versions[item.target_version - 1];
      const heading = node("div", "project-pair-row-heading");
      heading.append(node("strong", "", `V${item.against_version} → V${item.target_version}`));
      heading.append(node("span", "project-pair-filename", version.filename));
      row.append(heading);
      const delta = project.task === "classification" ? item.accuracy_change * 100 : item.mae_change;
      const improved = project.task === "classification" ? delta > 0 : delta < 0;
      const worsened = project.task === "classification" ? delta < 0 : delta > 0;
      row.append(node("strong", `project-pair-change ${improved ? "project-gain" : worsened ? "project-loss" : ""}`,
        `${delta > 0 ? "+" : ""}${delta.toFixed(project.task === "classification" ? 1 : 3)} ${project.task === "classification" ? "pp accuracy" : "MAE"}`));
      const bars = node("div", "project-pair-bars");
      bars.append(bar(project.task === "classification" ? "Wrong → correct" : "Error reduced", item.improved, String(item.improved), "project-pair-improved", stepScale));
      bars.append(bar(project.task === "classification" ? "Correct → wrong" : "Error increased", item.regressed, String(item.regressed), "project-pair-regressed", stepScale));
      row.append(bars);
      const action = node("button", "secondary-action", `Inspect V${item.against_version} → V${item.target_version}`);
      action.type = "button";
      action.addEventListener("click", async () => {
        await inspectSavedPair(item.against_version, item.target_version, action);
        pairDetail.scrollIntoView({ behavior: "smooth", block: "start" });
      });
      row.append(action);
      stepChart.append(row);
    });
    stepwise.append(stepChart);
    comparison.append(stepwise);
    const explanations = node("details", "project-baseline-panel");
    explanations.append(node("summary", "", "How did feature explanations change across versions?"));
    const explanationBody = node("div", "");
    const explanationButton = node("button", "secondary-action", "Calculate and save explanation rankings");
    explanationButton.type = "button";
    explanationButton.addEventListener("click", async () => {
      explanationButton.disabled = true;
      explanationBody.replaceChildren(node("p", "table-note", "Calculating explanations for saved models. This can take a minute…"));
      try {
        const result = await request(`/api/projects/${project.id}/explanations`);
        renderExplanationTimeline(explanationBody, result);
        explanationButton.remove();
      } catch (error) {
        explanationBody.replaceChildren(node("p", "project-loss", `Could not calculate explanations: ${error.message}`));
        explanationButton.disabled = false;
      }
    });
    explanations.append(node("p", "table-note", "Available for tabular classification projects. Results are saved with this project and included in its backup. Models without a compatible method are marked unavailable."), explanationButton, explanationBody);
    comparison.append(explanations);
    const baselinePanel = node("details", "project-baseline-panel");
    baselinePanel.append(node("summary", "", "Compare later versions with one baseline"));
    const baselinePicker = node("label", "project-class-picker", "Baseline version");
    const baselineSelect = node("select", "");
    versions.slice(0, -1).forEach((version) => {
      const option = node("option", "", `V${version.number} · ${version.filename}`);
      option.value = String(version.number);
      baselineSelect.append(option);
    });
    baselineSelect.value = String(project.baseline_version || 1);
    baselinePicker.append(baselineSelect);
    baselinePanel.append(baselinePicker);
    const baselineMessage = node("p", "table-note", `Saved baseline: V${baselineSelect.value}. Changing the selection saves it for this project.`);
    baselineMessage.setAttribute("role", "status");
    baselinePanel.append(baselineMessage);
    const baselineResults = node("div", "");
    const drawBaseline = () => {
      baselineResults.replaceChildren();
      const baseline = versions.find((version) => String(version.number) === baselineSelect.value);
      const baselineValue = project.task === "regression" ? baseline.metrics.mae : baseline.metrics.accuracy * 100;
      baselineResults.append(node("p", "table-note", `Using V${baseline.number} as the reference on the same ${project.sample_count} saved samples. Later versions are listed in time order.`));
      const table = node("table", "comparison-table");
      const header = node("tr");
      ["Later version", project.task === "regression" ? "MAE" : "Accuracy", project.task === "regression" ? "MAE change vs baseline" : "Accuracy change vs baseline", "Detail"].forEach((label) => header.append(node("th", "", label)));
      table.append(header);
      versions.filter((version) => version.number > baseline.number).forEach((version) => {
        const row = node("tr");
        const value = project.task === "regression" ? version.metrics.mae : version.metrics.accuracy * 100;
        const delta = value - baselineValue;
        const better = project.task === "regression" ? delta < 0 : delta > 0;
        const worse = project.task === "regression" ? delta > 0 : delta < 0;
        row.append(node("td", "", `V${version.number} · ${version.filename}`));
        row.append(node("td", "", project.task === "regression" ? value.toFixed(3) : `${value.toFixed(1)}%`));
        row.append(node("td", better ? "project-gain" : worse ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(project.task === "regression" ? 3 : 1)}${project.task === "regression" ? "" : " pp"}`));
        const action = node("button", "secondary-action", "Inspect pair");
        action.type = "button";
        action.addEventListener("click", () => inspectSavedPair(baseline.number, version.number, action));
        const cell = node("td");
        cell.append(action);
        row.append(cell);
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      baselineResults.append(scroll);
      if (project.task === "classification") {
        const laterVersions = versions.filter((version) => version.number > baseline.number);
        const heatmap = node("section", "project-class-heatmap");
        heatmap.append(node("h4", "", "Class accuracy change from this baseline"));
        heatmap.append(node("p", "table-note", "Each cell shows the change in percentage points on the same saved samples. Green improved; orange regressed. These are descriptive differences, not significance tests."));
        const classTable = node("table", "comparison-table");
        const classHead = node("tr");
        ["Actual class", ...laterVersions.map((version) => `V${version.number}`)].forEach((label) => {
          const heading = node("th", "", label);
          heading.scope = "col";
          classHead.append(heading);
        });
        classTable.append(classHead);
        Object.entries(report.class_trends).forEach(([label, points]) => {
          const reference = points.find((point) => point.version === baseline.number);
          if (!reference) return;
          const row = node("tr");
          const rowHeading = node("th", "", label);
          rowHeading.scope = "row";
          row.append(rowHeading);
          laterVersions.forEach((version) => {
            const point = points.find((entry) => entry.version === version.number);
            if (!point) {
              row.append(node("td", "", "—"));
              return;
            }
            const delta = (point.accuracy - reference.accuracy) * 100;
            const rounded = Number(delta.toFixed(1));
            const cell = node("td", rounded > 0 ? "project-heat-gain" : rounded < 0 ? "project-heat-loss" : "project-heat-even", `${rounded > 0 ? "+" : ""}${rounded.toFixed(1)} pp`);
            cell.title = `${label}: V${baseline.number} ${(reference.accuracy * 100).toFixed(1)}% → V${version.number} ${(point.accuracy * 100).toFixed(1)}% (${point.count} samples)`;
            row.append(cell);
          });
          classTable.append(row);
        });
        const classScroll = node("div", "table-scroll");
        classScroll.append(classTable);
        heatmap.append(classScroll);
        baselineResults.append(heatmap);
      }
    };
    baselineSelect.addEventListener("change", async () => {
      const previous = String(project.baseline_version || 1);
      baselineSelect.disabled = true;
      baselineMessage.textContent = "Saving baseline…";
      try {
        const form = new FormData();
        form.append("version", baselineSelect.value);
        const updated = await request(`/api/projects/${project.id}/baseline`, { method: "POST", body: form });
        project.baseline_version = updated.baseline_version;
        if (selected?.id === project.id) {
          selected.baseline_version = updated.baseline_version;
          timeline.querySelectorAll(".project-version").forEach((card, index) => {
            card.querySelector(".project-baseline-badge")?.remove();
            if (versions[index].number === updated.baseline_version) card.insertBefore(node("span", "project-baseline-badge", "Saved baseline"), card.children[1]);
          });
        }
        baselineMessage.textContent = `Saved baseline: V${updated.baseline_version}. New versions will continue to use this reference.`;
        earlierSelect.value = String(updated.baseline_version);
        laterSelect.value = String(versions.at(-1).number);
        syncLaterVersion();
        pairDetail.dataset.requestId = String((Number(pairDetail.dataset.requestId) || 0) + 1);
        pairDetail.replaceChildren();
        drawSavedBaselineSummary();
        drawBaseline();
        if (reviewPanel) {
          try {
            const updatedReport = await request(`/api/projects/${project.id}/compare`);
            renderReviewQueue(reviewBody, updatedReport.review_queue, updatedReport.project);
          } catch (error) {
            reviewBody.replaceChildren(node("p", "project-loss", `Could not refresh review cases: ${error.message}`));
          }
        }
      } catch (error) {
        baselineSelect.value = previous;
        baselineMessage.textContent = `Could not save baseline: ${error.message}`;
      } finally { baselineSelect.disabled = false; }
    });
    drawBaseline();
    baselinePanel.append(baselineResults);
    comparison.append(baselinePanel);
    if (project.task === "classification") {
      const classBox = node("div", "project-class-results");
      classBox.append(node("h4", "", "Class accuracy over time"));
      if (report.persistent_weak_classes.length) classBox.append(node("p", "project-loss", `Below 80% in every version: ${report.persistent_weak_classes.join(", ")}`));
      const classPicker = node("label", "project-class-picker", "Show trend for actual class");
      const classSelect = node("select", "");
      const classNames = Object.keys(report.class_trends);
      classNames.forEach((name) => { const option = node("option", "", name); option.value = name; classSelect.append(option); });
      classPicker.append(classSelect);
      classBox.append(classPicker);
      const classChart = node("div", "");
      const drawClass = () => {
        const points = report.class_trends[classSelect.value];
        classChart.replaceChildren(renderTrendLine(versions, points.map((point) => point.accuracy * 100), {
          label: `${classSelect.value} accuracy (${points[0].count} samples)`, unit: "%", higherIsBetter: true,
        }));
      };
      classSelect.addEventListener("change", drawClass);
      if (classNames.length) drawClass();
      classBox.append(classChart);
      const table = node("table", "comparison-table");
      const header = node("tr");
      ["Class", ...versions.map((version) => `V${version.number}`), "V1 → latest"].forEach((label) => header.append(node("th", "", label)));
      table.append(header);
      Object.entries(report.class_trends).forEach(([label, points]) => {
        const row = node("tr");
        row.append(node("td", "", label));
        points.forEach((point) => row.append(node("td", "", `${(point.accuracy * 100).toFixed(1)}%`)));
        const delta = (points.at(-1).accuracy - points[0].accuracy) * 100;
        row.append(node("td", delta > 0 ? "project-gain" : delta < 0 ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp`));
        table.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(table);
      classBox.append(scroll);
      comparison.append(classBox);
      const failures = node("details", "project-baseline-panel");
      failures.append(node("summary", "", `Samples wrong in every saved version: ${report.persistent_failure_total ?? 0}`));
      failures.append(node("p", "table-note", "These same labelled samples were misclassified by every saved model. The table shows up to 30 examples in dataset order; predictions may differ between versions."));
      if (report.persistent_failures?.length) {
        const failureTable = node("table", "comparison-table");
        const failureHead = node("tr");
        ["Sample", "Actual", ...versions.map((version) => `V${version.number} prediction`)].forEach((label) => {
          const heading = node("th", "", label);
          heading.scope = "col";
          failureHead.append(heading);
        });
        failureTable.append(failureHead);
        report.persistent_failures.forEach((sample) => {
          const row = node("tr");
          row.append(node("td", "", sample.sample_id), node("td", "", String(sample.actual)));
          sample.predictions.forEach((prediction) => row.append(node("td", "project-loss", String(prediction))));
          failureTable.append(row);
        });
        const failureScroll = node("div", "table-scroll");
        failureScroll.append(failureTable);
        failures.append(failureScroll);
      }
      comparison.append(failures);
    }
    const sampleBox = node("div", "project-samples");
    sampleBox.append(node("h4", "", project.task === "classification" ? "Samples with changed predictions" : "Largest sample error changes"));
    sampleBox.append(node("p", "table-note", `Showing ${report.sample_changes.length} of ${report.sample_change_total} samples.`));
    const table = node("table", "comparison-table");
    const header = node("tr");
    ["Sample", "Actual", ...versions.map((version) => `V${version.number}`)].forEach((label) => header.append(node("th", "", label)));
    table.append(header);
    report.sample_changes.forEach((sample) => {
      const row = node("tr");
      row.append(node("td", "", sample.sample_id), node("td", "", String(sample.actual)));
      sample.predictions.forEach((prediction, index) => row.append(node("td", sample.correct ? sample.correct[index] ? "project-gain" : "project-loss" : "", String(prediction))));
      table.append(row);
    });
    const scroll = node("div", "table-scroll");
    scroll.append(table);
    sampleBox.append(scroll);
    comparison.append(sampleBox);
    comparison.hidden = false;
    comparison.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function loadPairDetail(container, projectId, against, target, filters, action) {
    if (action) action.disabled = true;
    const requestId = String((Number(container.dataset.requestId) || 0) + 1);
    container.dataset.requestId = requestId;
    container.replaceChildren(node("p", "table-note", "Loading this version pair…"));
    const parameters = new URLSearchParams({ against: String(against), version: String(target), offset: String(filters.offset || 0) });
    if (filters.status) parameters.set("status", filters.status);
    if (filters.classLabel) parameters.set("class", filters.classLabel);
    try {
      const report = await request(`/api/projects/${projectId}/pair?${parameters}`);
      if (selected?.id === projectId && container.dataset.requestId === requestId) renderPairDetail(container, report, projectId, against, target, filters);
    } catch (error) { if (container.dataset.requestId === requestId) container.replaceChildren(node("p", "project-loss", error.message)); }
    finally { if (action) action.disabled = false; }
  }

  function renderPairDetail(container, report, projectId, against, target, filters) {
    container.replaceChildren();
    const oldVersion = report.against_version;
    const newVersion = report.target_version;
    container.append(node("h4", "", `V${oldVersion.number} (${oldVersion.filename}) → V${newVersion.number} (${newVersion.filename})`));
    const summary = report.summary;
    container.append(node("p", "table-note", report.task === "classification"
      ? `${summary.improved} wrong → correct · ${summary.regressed} correct → wrong · ${(summary.prediction_agreement * 100).toFixed(1)}% prediction agreement`
      : `${summary.improved} samples improved · ${summary.regressed} samples worsened`));
    if (report.class_changes.length) {
      const classTable = node("table", "comparison-table");
      const header = node("tr");
      ["Class", "Samples", "Earlier accuracy", "New accuracy", "Change"].forEach((label) => header.append(node("th", "", label)));
      classTable.append(header);
      report.class_changes.forEach((item) => {
        const row = node("tr");
        const delta = item.change * 100;
        row.append(node("td", "", item.label), node("td", "", String(item.count)),
          node("td", "", `${(item.old_accuracy * 100).toFixed(1)}%`),
          node("td", "", `${(item.new_accuracy * 100).toFixed(1)}%`),
          node("td", delta > 0 ? "project-gain" : delta < 0 ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp`));
        classTable.append(row);
      });
      const scroll = node("div", "table-scroll");
      scroll.append(classTable);
      container.append(scroll);
    }
    container.append(node("h5", "", "Changed samples"));
    const controls = node("div", "project-sample-filters");
    const statusLabel = node("label", "", report.task === "classification" ? "Transition" : "Outcome");
    const statusSelect = node("select", "");
    const statuses = report.task === "classification"
      ? [["", "All changes"], ["correct_to_wrong", "Correct → wrong"], ["wrong_to_correct", "Wrong → correct"], ["changed_same_correctness", "Prediction changed"]]
      : [["", "All changes"], ["worsened", "Worsened"], ["improved", "Improved"]];
    statuses.forEach(([value, label]) => { const option = node("option", "", label); option.value = value; statusSelect.append(option); });
    statusSelect.value = filters.status || "";
    statusSelect.addEventListener("change", () => loadPairDetail(container, projectId, against, target, { ...filters, status: statusSelect.value, offset: 0 }));
    statusLabel.append(statusSelect);
    controls.append(statusLabel);
    if (report.task === "classification") {
      const classLabel = node("label", "", "Actual class");
      const classSelect = node("select", "");
      const all = node("option", "", "All classes");
      all.value = "";
      classSelect.append(all);
      report.available_classes.forEach((name) => { const option = node("option", "", name); option.value = name; classSelect.append(option); });
      classSelect.value = filters.classLabel || "";
      classSelect.addEventListener("change", () => loadPairDetail(container, projectId, against, target, { ...filters, classLabel: classSelect.value, offset: 0 }));
      classLabel.append(classSelect);
      controls.append(classLabel);
    }
    container.append(controls);
    const first = report.sample_change_total ? report.sample_offset + 1 : 0;
    const last = report.sample_offset + report.sample_changes.length;
    container.append(node("p", "table-note", `Showing ${first}–${last} of ${report.sample_change_total} matching changed samples (${report.unfiltered_sample_change_total} total).`));
    const sampleTable = node("table", "comparison-table");
    const header = node("tr");
    (report.task === "classification"
      ? [...(report.has_images ? ["Image"] : []), "Sample", "Actual", `V${oldVersion.number}`, `V${newVersion.number}`, "Transition"]
      : ["Sample", "Actual", `V${oldVersion.number} prediction`, `V${newVersion.number} prediction`, "Absolute error change"])
      .forEach((label) => header.append(node("th", "", label)));
    sampleTable.append(header);
    report.sample_changes.forEach((item) => {
      const row = node("tr");
      if (report.has_images) {
        const cell = node("td", "");
        if (item.has_image) {
          const thumbnail = node("img", "project-sample-image");
          thumbnail.src = `/api/projects/${selected.id}/image?sample_id=${encodeURIComponent(item.sample_id)}`;
          thumbnail.alt = `Sample ${item.sample_id}`;
          thumbnail.loading = "lazy";
          cell.append(thumbnail);
        } else {
          cell.textContent = "—";
        }
        row.append(cell);
      }
      row.append(node("td", "", item.sample_id), node("td", "", String(item.actual)),
        node("td", "", String(item.old_prediction)), node("td", "", String(item.new_prediction)));
      if (report.task === "classification") {
        const labels = { wrong_to_correct: "Wrong → correct", correct_to_wrong: "Correct → wrong", changed_same_correctness: "Prediction changed" };
        row.append(node("td", item.transition === "wrong_to_correct" ? "project-gain" : item.transition === "correct_to_wrong" ? "project-loss" : "", labels[item.transition]));
      } else {
        row.append(node("td", item.error_change < 0 ? "project-gain" : "project-loss", item.error_change.toFixed(3)));
      }
      sampleTable.append(row);
    });
    const scroll = node("div", "table-scroll");
    scroll.append(sampleTable);
    container.append(scroll);
    if (report.sample_offset > 0 || report.has_more_samples) {
      const pages = node("div", "project-sample-pages");
      const previous = node("button", "secondary-action", "Previous 100");
      previous.type = "button";
      previous.disabled = report.sample_offset === 0;
      previous.addEventListener("click", () => loadPairDetail(container, projectId, against, target, { ...filters, offset: Math.max(0, report.sample_offset - report.sample_limit) }));
      const next = node("button", "secondary-action", "Next 100");
      next.type = "button";
      next.disabled = !report.has_more_samples;
      next.addEventListener("click", () => loadPairDetail(container, projectId, against, target, { ...filters, offset: report.sample_offset + report.sample_limit }));
      pages.append(previous, next);
      container.append(pages);
    }
    container.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  picker.addEventListener("change", async () => {
    message.textContent = "";
    if (!picker.value) { selected = null; detail.hidden = true; return; }
    try { renderProject(await request(`/api/projects/${picker.value}`)); }
    catch (error) { message.textContent = error.message; }
  });
  exportButton.addEventListener("click", () => {
    if (!selected) return;
    const link = node("a");
    link.href = `/api/projects/${selected.id}/export`;
    link.download = `project-${selected.id.slice(0, 8)}.zip`;
    document.body.append(link);
    link.click();
    link.remove();
  });
  importForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = importForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = "Checking and restoring the project backup…";
    try {
      const project = await request("/api/projects/import", { method: "POST", body: new FormData(importForm) });
      await refresh(project.id);
      importForm.reset();
      importForm.closest("details").open = false;
      message.textContent = `Restored ${project.name} with ${project.versions.length} saved versions as a separate local project.`;
    } catch (error) { message.textContent = error.message; }
    finally { button.disabled = false; }
  });
  createForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = createForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = `Creating project and evaluating ${historicalFiles.length + 1} saved versions…`;
    try {
      const formData = new FormData(createForm);
      historicalFiles.forEach((file, index) => formData.append(`history_${index + 1}`, file));
      const project = await request("/api/projects", { method: "POST", body: formData });
      await refresh(project.id);
      createForm.reset();
      historicalFiles = [];
      renderFileOrder(historicalFiles, historyOrder, 2);
      document.querySelector("#create-project-panel").open = false;
      message.textContent = `${project.versions.length} versions saved locally. You can upload one or more new versions later.`;
    } catch (error) { message.textContent = error.message; }
    finally { button.disabled = false; }
  });
  versionForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selected) return;
    if (!newModelFiles.length) { message.textContent = "Choose at least one new model."; return; }
    const button = versionForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = `Evaluating ${newModelFiles.length} new model${newModelFiles.length === 1 ? "" : "s"} on ${selected.sample_count} saved samples…`;
    try {
      const formData = new FormData(versionForm);
      newModelFiles.forEach((file, index) => formData.append(`model_${index + 1}`, file));
      const project = await request(`/api/projects/${selected.id}/versions`, { method: "POST", body: formData });
      renderProject(project);
      versionForm.reset();
      newModelFiles = [];
      renderFileOrder(newModelFiles, newModelOrder, project.versions.length + 1);
      await refresh(project.id);
      message.textContent = `Saved through V${project.versions.length}. Click “Compare saved versions” to compare the latest with all earlier versions.`;
    } catch (error) { message.textContent = error.message; }
    finally { button.disabled = false; }
  });
  compareButton.addEventListener("click", async () => {
    if (!selected) return;
    compareButton.disabled = true;
    message.textContent = "Comparing saved versions…";
    try {
      renderComparison(await request(`/api/projects/${selected.id}/compare`));
      message.textContent = "Comparison ready.";
    } catch (error) { message.textContent = error.message; }
    finally { compareButton.disabled = false; }
  });
  refresh().catch(() => { message.textContent = "Start the local dashboard server to use saved projects."; });
})();
