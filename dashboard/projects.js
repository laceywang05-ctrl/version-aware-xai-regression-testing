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
  const versionForm = document.querySelector("#add-version-form");
  let selected = null;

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

  function renderProject(project) {
    selected = project;
    detail.hidden = false;
    comparison.hidden = true;
    comparison.replaceChildren();
    context.textContent = `${project.name} · ${project.task} · ${project.sample_count} fixed test samples · ${project.versions.length} saved version${project.versions.length === 1 ? "" : "s"}`;
    timeline.replaceChildren();
    for (const version of project.versions) {
      const card = node("article", "project-version");
      card.append(node("strong", "", `V${version.number} · ${version.filename}`));
      card.append(node("span", "", new Date(version.created_at).toLocaleString()));
      card.append(node("b", "", metric(version, project.task)));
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

  function renderComparison(report) {
    const project = report.project;
    const versions = project.versions;
    comparison.replaceChildren();
    comparison.append(node("h3", "", `${project.name}: V1–V${versions.length} comparison`));
    comparison.append(node("p", "table-note", "All versions were evaluated on this project's same saved labelled samples."));
    const chart = node("div", "project-trend");
    const values = versions.map((version) => project.task === "regression" ? version.metrics.mae : version.metrics.accuracy * 100);
    const maximum = project.task === "regression" ? Math.max(...values, 1) : 100;
    versions.forEach((version, index) => {
      const row = node("div", "project-trend-row");
      row.append(node("span", "", `V${version.number}`));
      const track = node("div", "project-trend-track");
      const bar = node("div", "project-trend-bar");
      bar.style.width = `${(values[index] / maximum) * 100}%`;
      track.append(bar);
      row.append(track, node("b", "", metric(version, project.task)));
      chart.append(row);
    });
    comparison.append(chart);
    const pairBox = node("div", "project-pair-results");
    pairBox.append(node("h4", "", `V${report.target_version} versus earlier versions`));
    const pairTable = node("table", "comparison-table");
    const pairHead = node("tr");
    (project.task === "classification" ? ["Earlier version", "Accuracy change", "Wrong → correct", "Correct → wrong"] : ["Earlier version", "MAE change (negative is better)"]).forEach((label) => pairHead.append(node("th", "", label)));
    pairTable.append(pairHead);
    report.comparisons.forEach((item) => {
      const row = node("tr");
      row.append(node("td", "", `V${item.against_version}`));
      if (project.task === "classification") {
        const delta = item.accuracy_change * 100;
        row.append(node("td", delta > 0 ? "project-gain" : delta < 0 ? "project-loss" : "", `${delta > 0 ? "+" : ""}${delta.toFixed(1)} pp`));
        row.append(node("td", "project-gain", String(item.improved)), node("td", "project-loss", String(item.regressed)));
      } else {
        row.append(node("td", item.mae_change < 0 ? "project-gain" : item.mae_change > 0 ? "project-loss" : "", item.mae_change.toFixed(3)));
      }
      pairTable.append(row);
    });
    const pairScroll = node("div", "table-scroll");
    pairScroll.append(pairTable);
    pairBox.append(pairScroll);
    comparison.append(pairBox);
    if (project.task === "classification") {
      const classBox = node("div", "project-class-results");
      classBox.append(node("h4", "", "Class accuracy over time"));
      if (report.persistent_weak_classes.length) classBox.append(node("p", "project-loss", `Below 80% in every version: ${report.persistent_weak_classes.join(", ")}`));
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

  picker.addEventListener("change", async () => {
    message.textContent = "";
    if (!picker.value) { selected = null; detail.hidden = true; return; }
    try { renderProject(await request(`/api/projects/${picker.value}`)); }
    catch (error) { message.textContent = error.message; }
  });
  createForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = createForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = "Creating project and evaluating V1…";
    try {
      const project = await request("/api/projects", { method: "POST", body: new FormData(createForm) });
      await refresh(project.id);
      createForm.reset();
      document.querySelector("#create-project-panel").open = false;
      message.textContent = "Project saved locally. Next time, upload only a new model.";
    } catch (error) { message.textContent = error.message; }
    finally { button.disabled = false; }
  });
  versionForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selected) return;
    const button = versionForm.querySelector('button[type="submit"]');
    button.disabled = true;
    message.textContent = `Evaluating the new model on ${selected.sample_count} saved samples…`;
    try {
      const project = await request(`/api/projects/${selected.id}/versions`, { method: "POST", body: new FormData(versionForm) });
      renderProject(project);
      versionForm.reset();
      await refresh(project.id);
      message.textContent = `V${project.versions.length} saved. Click “Compare saved versions” to inspect changes.`;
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
