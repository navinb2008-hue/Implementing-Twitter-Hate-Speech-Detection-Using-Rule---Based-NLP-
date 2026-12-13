/* Frontend controller for Twitter Hate-Speech Detection (Rule-Based NLP) */

const PAGE_TITLES = {
  dashboard: "Analytics Dashboard",
  detector: "Hate Speech Detector",
  preprocessing: "Text Preprocessing Pipeline",
  history: "Analysis History",
  evaluation: "Evaluation Metrics",
  about: "About Project",
};

const state = {
  charts: {
    distribution: null,
    scores: null,
    evaluation: null,
  },
  sampleDataset: [],
  lastPreprocessing: null,
  historyDebounce: null,
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function categoryBadgeClass(category) {
  if (category === "Hate Speech") return "cat-hate";
  if (category === "Offensive Language") return "cat-offensive";
  return "cat-neutral";
}

function showToast(message) {
  const toast = document.getElementById("toastBox");
  toast.textContent = message;
  toast.classList.remove("hidden");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => {
    toast.classList.add("hidden");
  }, 3200);
}

function switchPage(pageName) {
  document.querySelectorAll(".page-view").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach((el) => el.classList.remove("active"));

  const targetView = document.getElementById(`page-${pageName}`);
  const targetNav = document.querySelector(`.nav-item[data-page="${pageName}"]`);
  if (targetView) targetView.classList.add("active");
  if (targetNav) targetNav.classList.add("active");

  document.getElementById("pageTitle").textContent = PAGE_TITLES[pageName] || "Dashboard";
  document.getElementById("sidebar").classList.remove("open");

  if (pageName === "dashboard") {
    loadDashboardStats();
  } else if (pageName === "history") {
    loadHistory();
  } else if (pageName === "evaluation") {
    loadEvaluationMetrics();
  } else if (pageName === "about") {
    loadAboutInfo();
  }
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || "Request failed");
  }
  return data;
}

/* -------------------- Dashboard & Charts -------------------- */

async function loadDashboardStats() {
  try {
    const { stats } = await apiFetch("/api/stats");
    renderDashboard(stats);
  } catch (err) {
    showToast(`Failed to load stats: ${err.message}`);
  }
}

function renderDashboard(stats) {
  document.getElementById("statTotal").textContent = stats.total_analyzed;
  document.getElementById("statHate").textContent = stats.counts.hate_speech;
  document.getElementById("statOffensive").textContent = stats.counts.offensive_language;
  document.getElementById("statNeutral").textContent = stats.counts.neutral;

  document.getElementById("statHatePct").textContent = `${stats.percentages.hate_speech}% of total`;
  document.getElementById("statOffensivePct").textContent = `${stats.percentages.offensive_language}% of total`;
  document.getElementById("statNeutralPct").textContent = `${stats.percentages.neutral}% of total`;

  renderRecentTable(stats.recent || []);
  renderDashboardCharts(stats);
}

function renderRecentTable(records) {
  const tbody = document.getElementById("recentHistoryBody");
  if (!records.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="4" class="empty-cell">No analyses yet. Enter a tweet or run the sample dataset test.</td>
      </tr>`;
    return;
  }

  tbody.innerHTML = records
    .map(
      (item) => `
      <tr>
        <td>${escapeHtml(item.original_text)}</td>
        <td class="cell-mono">${escapeHtml(item.preprocessed_text)}</td>
        <td><span class="category-badge ${categoryBadgeClass(item.category)}">${escapeHtml(item.category)}</span></td>
        <td>${escapeHtml(item.created_at)}</td>
      </tr>`
    )
    .join("");
}

function renderDashboardCharts(stats) {
  if (typeof Chart === "undefined") return;

  const counts = [
    stats.counts.hate_speech,
    stats.counts.offensive_language,
    stats.counts.neutral,
  ];
  const avgScores = [
    stats.average_scores.hate_speech,
    stats.average_scores.offensive_language,
    stats.average_scores.neutral,
  ];

  const distCtx = document.getElementById("distributionChart").getContext("2d");
  if (state.charts.distribution) state.charts.distribution.destroy();
  state.charts.distribution = new Chart(distCtx, {
    type: "doughnut",
    data: {
      labels: ["Hate Speech", "Offensive Language", "Neutral"],
      datasets: [
        {
          data: counts.some((v) => v > 0) ? counts : [0, 0, 0],
          backgroundColor: ["#f43f5e", "#f59e0b", "#10b981"],
          borderColor: "#111934",
          borderWidth: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: "bottom",
          labels: { color: "#cbd5e1", padding: 16 },
        },
      },
    },
  });

  const scoreCtx = document.getElementById("scoresChart").getContext("2d");
  if (state.charts.scores) state.charts.scores.destroy();
  state.charts.scores = new Chart(scoreCtx, {
    type: "bar",
    data: {
      labels: ["Hate Speech", "Offensive Language", "Neutral"],
      datasets: [
        {
          label: "Analyzed Count",
          data: counts,
          backgroundColor: "rgba(139, 92, 246, 0.75)",
          borderColor: "#a78bfa",
          borderWidth: 1,
          borderRadius: 6,
        },
        {
          label: "Avg Rule Score",
          data: avgScores,
          backgroundColor: "rgba(96, 165, 250, 0.72)",
          borderColor: "#60a5fa",
          borderWidth: 1,
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          ticks: { color: "#cbd5e1" },
          grid: { color: "rgba(148, 163, 184, 0.1)" },
        },
        y: {
          beginAtZero: true,
          ticks: { color: "#cbd5e1" },
          grid: { color: "rgba(148, 163, 184, 0.1)" },
        },
      },
      plugins: {
        legend: {
          labels: { color: "#cbd5e1" },
        },
      },
    },
  });
}

/* -------------------- Detector & Preprocessing -------------------- */

async function handleAnalyzeText() {
  const inputEl = document.getElementById("tweetInput");
  const errorEl = document.getElementById("detectorError");
  const text = inputEl.value;

  errorEl.classList.add("hidden");
  errorEl.textContent = "";

  try {
    const data = await apiFetch("/api/analyze", {
      method: "POST",
      body: JSON.stringify({ text, save: true }),
    });
    renderDetectionResult(data.result);
    renderPreprocessingSteps(data.result.preprocessing);
    renderDashboard(data.stats);
    showToast(`Classified as ${data.result.category} & saved to history`);
  } catch (err) {
    errorEl.textContent = err.message;
    errorEl.classList.remove("hidden");
  }
}

function renderDetectionResult(result) {
  const card = document.getElementById("resultCard");
  card.classList.remove("hidden");

  const badge = document.getElementById("resCategoryBadge");
  badge.textContent = result.category;
  badge.className = `category-badge ${categoryBadgeClass(result.category)}`;

  const priorityBadge = document.getElementById("resPriorityBadge");
  priorityBadge.classList.toggle("hidden", !result.priority_triggered);

  document.getElementById("resConfidence").textContent = `${result.confidence}%`;
  document.getElementById("resOriginalText").textContent = result.original_text;
  document.getElementById("resPreprocessedText").textContent = result.preprocessing.preprocessed_text;

  const tokensWrap = document.getElementById("resTokens");
  tokensWrap.innerHTML = result.preprocessing.stemmed_tokens
    .map((tok) => `<span class="token-pill">${escapeHtml(tok)}</span>`)
    .join("");

  // Score bars normalized against max score
  const scores = result.scores;
  const maxVal = Math.max(scores.hate_speech, scores.offensive_language, scores.neutral, 1);
  document.getElementById("barHate").style.width = `${(scores.hate_speech / maxVal) * 100}%`;
  document.getElementById("barOffensive").style.width = `${(scores.offensive_language / maxVal) * 100}%`;
  document.getElementById("barNeutral").style.width = `${(scores.neutral / maxVal) * 100}%`;
  document.getElementById("valHate").textContent = scores.hate_speech;
  document.getElementById("valOffensive").textContent = scores.offensive_language;
  document.getElementById("valNeutral").textContent = scores.neutral;

  const kwWrap = document.getElementById("resKeywords");
  if (result.detected_keywords.length) {
    kwWrap.innerHTML = result.detected_keywords
      .map(
        (kw) =>
          `<span class="category-badge ${categoryBadgeClass(kw.category)}">${escapeHtml(
            kw.keyword
          )} &times;${kw.count} (+${kw.total_weight})</span>`
      )
      .join("");
  } else {
    kwWrap.innerHTML = `<span class="muted-text">No dictionary keywords matched.</span>`;
  }

  const patWrap = document.getElementById("resPatterns");
  if (result.matched_patterns.length) {
    patWrap.innerHTML = result.matched_patterns
      .map(
        (p) =>
          `<span class="category-badge ${categoryBadgeClass(p.category)}">${escapeHtml(
            p.name
          )}: "${escapeHtml(p.matched_text)}"</span>`
      )
      .join("");
  } else {
    patWrap.innerHTML = `<span class="muted-text">No linguistic regex pattern triggered.</span>`;
  }

  document.getElementById("resReason").textContent = result.reason;
}

function renderPreprocessingSteps(prep) {
  state.lastPreprocessing = prep;
  document.getElementById("prepInput").value = prep.original_text;
  document.getElementById("prepOriginal").textContent = prep.original_text;
  document.getElementById("prepLower").textContent = prep.lowercased_text;
  document.getElementById("prepCleaned").textContent = prep.cleaned_text;
  document.getElementById("prepFinalText").textContent = prep.preprocessed_text;

  document.getElementById("prepRawTokens").innerHTML = prep.raw_tokens
    .map((t) => `<span class="token-pill">${escapeHtml(t)}</span>`)
    .join("");

  document.getElementById("prepRemovedStopwords").innerHTML = prep.removed_stopwords.length
    ? prep.removed_stopwords.map((t) => `<span class="token-pill">${escapeHtml(t)}</span>`).join("")
    : `<span class="muted-text">None removed</span>`;

  document.getElementById("prepFilteredTokens").innerHTML = prep.filtered_tokens.length
    ? prep.filtered_tokens.map((t) => `<span class="token-pill">${escapeHtml(t)}</span>`).join("")
    : `<span class="muted-text">All tokens were stopwords</span>`;

  document.getElementById("prepStemmedTokens").innerHTML = prep.stemmed_tokens
    .map((t) => `<span class="token-pill">${escapeHtml(t)}</span>`)
    .join("");
}

async function handleRunPreprocessingOnly() {
  const input = document.getElementById("prepInput").value;
  const errEl = document.getElementById("prepError");
  errEl.classList.add("hidden");

  try {
    const data = await apiFetch("/api/preprocess", {
      method: "POST",
      body: JSON.stringify({ text: input }),
    });
    renderPreprocessingSteps(data.preprocessing);
    showToast("Preprocessing pipeline updated");
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
}

/* -------------------- Sample Dataset Testing -------------------- */

async function preloadSampleDataset() {
  try {
    const data = await apiFetch("/api/sample-dataset");
    state.sampleDataset = data.samples || [];
  } catch (err) {
    console.warn("Could not preload sample dataset:", err);
  }
}

async function handleRunSampleDatasetTest() {
  try {
    const data = await apiFetch("/api/sample-dataset/test", {
      method: "POST",
      body: JSON.stringify({ save_to_history: true }),
    });

    switchPage("dashboard");
    renderDashboard(data.stats);

    const panel = document.getElementById("sampleTestPanel");
    panel.classList.remove("hidden");
    document.getElementById("sampleTestSummary").innerHTML = `
      Tested <strong>${data.tested_count}</strong> labelled sample tweets &bull;
      Matched Expected Label: <strong>${data.correct_count} / ${data.tested_count} (${data.accuracy}%)</strong> &bull;
      Records saved to SQLite analysis history.
    `;

    document.getElementById("sampleTestTableBody").innerHTML = data.items
      .map(
        (item) => `
        <tr>
          <td><strong>${escapeHtml(item.id)}</strong></td>
          <td>${escapeHtml(item.text)}</td>
          <td><span class="category-badge ${categoryBadgeClass(item.expected)}">${escapeHtml(item.expected)}</span></td>
          <td><span class="category-badge ${categoryBadgeClass(item.predicted)}">${escapeHtml(item.predicted)}</span></td>
          <td>${item.correct ? '<span class="category-badge cat-neutral">Match</span>' : '<span class="category-badge cat-hate">Mismatch</span>'}</td>
        </tr>`
      )
      .join("");

    showToast(`Batch test completed: ${data.correct_count}/${data.tested_count} matched (${data.accuracy}%)`);
  } catch (err) {
    showToast(`Batch test failed: ${err.message}`);
  }
}

function loadRandomSampleIntoDetector() {
  if (!state.sampleDataset.length) return;
  const pick = state.sampleDataset[Math.floor(Math.random() * state.sampleDataset.length)];
  const textarea = document.getElementById("tweetInput");
  textarea.value = pick.text;
  updateCharCounter();
  showToast(`Loaded sample ${pick.id} (Expected: ${pick.label})`);
}

/* -------------------- Analysis History -------------------- */

async function loadHistory() {
  const search = document.getElementById("historySearch").value;
  const category = document.getElementById("historyFilter").value;
  const params = new URLSearchParams({ search, category });

  try {
    const data = await apiFetch(`/api/history?${params.toString()}`);
    document.getElementById("historyCountBadge").textContent = `${data.count} record${data.count === 1 ? "" : "s"}`;
    renderHistoryTable(data.history);
  } catch (err) {
    showToast(`Failed to load history: ${err.message}`);
  }
}

function renderHistoryTable(records) {
  const tbody = document.getElementById("historyTableBody");
  if (!records.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" class="empty-cell">No matching analysis records found.</td>
      </tr>`;
    return;
  }

  tbody.innerHTML = records
    .map(
      (item) => `
      <tr>
        <td>${escapeHtml(item.original_text)}</td>
        <td class="cell-mono">${escapeHtml(item.preprocessed_text)}</td>
        <td><span class="category-badge ${categoryBadgeClass(item.category)}">${escapeHtml(item.category)}</span></td>
        <td>${escapeHtml(item.reason)}</td>
        <td style="white-space: nowrap;">${escapeHtml(item.created_at)}</td>
        <td>
          <button class="btn btn-danger btn-sm delete-row-btn" data-id="${item.id}">Delete</button>
        </td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll(".delete-row-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-id");
      try {
        const res = await apiFetch(`/api/history/${id}`, { method: "DELETE" });
        renderDashboard(res.stats);
        loadHistory();
        showToast("Record deleted");
      } catch (err) {
        showToast(`Delete failed: ${err.message}`);
      }
    });
  });
}

async function clearAllHistory() {
  try {
    const res = await apiFetch("/api/history", { method: "DELETE" });
    document.getElementById("confirmModal").classList.add("hidden");
    renderDashboard(res.stats);
    loadHistory();
    showToast(`Cleared ${res.removed_count} record(s) from SQLite`);
  } catch (err) {
    showToast(`Failed to clear history: ${err.message}`);
  }
}

/* -------------------- Evaluation Metrics -------------------- */

async function loadEvaluationMetrics() {
  try {
    const { evaluation } = await apiFetch("/api/evaluation");
    renderEvaluation(evaluation);
  } catch (err) {
    showToast(`Evaluation error: ${err.message}`);
  }
}

function renderEvaluation(ev) {
  document.getElementById("evalMethodologyNote").textContent = ev.methodology_note;
  document.getElementById("evalAccuracy").textContent = `${ev.accuracy}%`;
  document.getElementById("evalCorrectCount").textContent = `${ev.correct_predictions} / ${ev.total_samples} correct`;
  document.getElementById("evalPrecision").textContent = `${ev.macro_precision}%`;
  document.getElementById("evalRecall").textContent = `${ev.macro_recall}%`;
  document.getElementById("evalF1").textContent = `${ev.macro_f1}%`;

  // Confusion Matrix table
  const cats = ev.categories;
  const cm = ev.confusion_matrix;
  let matrixHtml = `<table class="matrix-table"><thead><tr><th>Actual \\ Predicted</th>`;
  cats.forEach((c) => {
    matrixHtml += `<th>${escapeHtml(c)}</th>`;
  });
  matrixHtml += `</tr></thead><tbody>`;

  cats.forEach((actual) => {
    matrixHtml += `<tr><th>${escapeHtml(actual)}</th>`;
    cats.forEach((pred) => {
      const val = cm[actual][pred];
      let cls = "";
      if (actual === pred) cls = "matrix-diag";
      else if (val > 0) cls = "matrix-offdiag-nonzero";
      matrixHtml += `<td class="${cls}">${val}</td>`;
    });
    matrixHtml += `</tr>`;
  });
  matrixHtml += `</tbody></table>`;
  document.getElementById("confusionMatrixContainer").innerHTML = matrixHtml;

  // Per-class table
  document.getElementById("perClassTableBody").innerHTML = cats
    .map((cls) => {
      const m = ev.per_class[cls];
      return `
        <tr>
          <td><span class="category-badge ${categoryBadgeClass(cls)}">${escapeHtml(cls)}</span></td>
          <td>${m.support}</td>
          <td>${m.tp}</td>
          <td>${m.fp}</td>
          <td>${m.fn}</td>
          <td><strong>${m.precision}%</strong></td>
          <td><strong>${m.recall}%</strong></td>
          <td><strong>${m.f1_score}%</strong></td>
        </tr>`;
    })
    .join("");

  // Predictions table
  document.getElementById("evalPredictionsBody").innerHTML = ev.predictions
    .map(
      (p) => `
      <tr>
        <td><strong>${escapeHtml(p.id)}</strong></td>
        <td>${escapeHtml(p.text)}</td>
        <td><span class="category-badge ${categoryBadgeClass(p.expected)}">${escapeHtml(p.expected)}</span></td>
        <td><span class="category-badge ${categoryBadgeClass(p.predicted)}">${escapeHtml(p.predicted)}</span></td>
        <td>${p.correct ? '<span class="category-badge cat-neutral">Correct</span>' : '<span class="category-badge cat-hate">Mismatch</span>'}</td>
      </tr>`
    )
    .join("");

  // Chart.js Evaluation Bar Chart
  if (typeof Chart !== "undefined") {
    const ctx = document.getElementById("evalChart").getContext("2d");
    if (state.charts.evaluation) state.charts.evaluation.destroy();
    state.charts.evaluation = new Chart(ctx, {
      type: "bar",
      data: {
        labels: cats,
        datasets: [
          {
            label: "Precision (%)",
            data: cats.map((c) => ev.per_class[c].precision),
            backgroundColor: "rgba(139, 92, 246, 0.8)",
            borderRadius: 6,
          },
          {
            label: "Recall (%)",
            data: cats.map((c) => ev.per_class[c].recall),
            backgroundColor: "rgba(96, 165, 250, 0.8)",
            borderRadius: 6,
          },
          {
            label: "F1-Score (%)",
            data: cats.map((c) => ev.per_class[c].f1_score),
            backgroundColor: "rgba(16, 185, 129, 0.8)",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#cbd5e1" }, grid: { color: "rgba(148,163,184,0.1)" } },
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { color: "#cbd5e1" },
            grid: { color: "rgba(148,163,184,0.1)" },
          },
        },
        plugins: {
          legend: { labels: { color: "#cbd5e1" } },
        },
      },
    });
  }
}

/* -------------------- About Page -------------------- */

async function loadAboutInfo() {
  try {
    const data = await apiFetch("/api/about");
    const d = data.dictionaries;
    document.getElementById("aboutDictionaryStats").innerHTML = `
      <span class="badge badge-purple">Hate Keywords: ${d.hate_keywords_count}</span>
      <span class="badge badge-purple">Offensive Keywords: ${d.offensive_keywords_count}</span>
      <span class="badge badge-purple">Neutral Keywords: ${d.neutral_keywords_count}</span>
      <span class="badge badge-neutral">Linguistic Regex Rules: ${d.pattern_rules_count}</span>
      <span class="badge badge-neutral">Sample Test Records: ${data.dataset_size}</span>
    `;
  } catch (err) {
    console.warn("Could not load about metadata", err);
  }
}

/* -------------------- Event Wiring -------------------- */

function updateCharCounter() {
  const len = document.getElementById("tweetInput").value.length;
  document.getElementById("charCounter").textContent = `${len} / 500 chars`;
}

document.addEventListener("DOMContentLoaded", () => {
  // Navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.getAttribute("data-page")));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.getAttribute("data-jump")));
  });
  document.getElementById("menuToggleBtn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  // Detector interactions
  const tweetInput = document.getElementById("tweetInput");
  tweetInput.addEventListener("input", updateCharCounter);
  document.getElementById("analyzeBtn").addEventListener("click", handleAnalyzeText);
  document.getElementById("clearInputBtn").addEventListener("click", () => {
    tweetInput.value = "";
    updateCharCounter();
    document.getElementById("detectorError").classList.add("hidden");
  });
  document.getElementById("detectorSampleBtn").addEventListener("click", loadRandomSampleIntoDetector);
  document.querySelectorAll(".chip-btn").forEach((chip) => {
    chip.addEventListener("click", () => {
      tweetInput.value = chip.getAttribute("data-preset") || "";
      updateCharCounter();
    });
  });

  // Preprocessing inspector
  document.getElementById("runPrepBtn").addEventListener("click", handleRunPreprocessingOnly);

  // Sample dataset test
  document.getElementById("testSampleDatasetBtn").addEventListener("click", handleRunSampleDatasetTest);
  document.getElementById("closeSamplePanelBtn").addEventListener("click", () => {
    document.getElementById("sampleTestPanel").classList.add("hidden");
  });

  // History search, filter, clear modal
  document.getElementById("historySearch").addEventListener("input", () => {
    clearTimeout(state.historyDebounce);
    state.historyDebounce = setTimeout(loadHistory, 200);
  });
  document.getElementById("historyFilter").addEventListener("change", loadHistory);

  const confirmModal = document.getElementById("confirmModal");
  document.getElementById("clearAllHistoryBtn").addEventListener("click", () => {
    confirmModal.classList.remove("hidden");
  });
  document.getElementById("cancelClearBtn").addEventListener("click", () => {
    confirmModal.classList.add("hidden");
  });
  document.getElementById("confirmClearBtn").addEventListener("click", clearAllHistory);

  // Evaluation
  document.getElementById("runEvaluationBtn").addEventListener("click", loadEvaluationMetrics);

  // Initial load
  loadDashboardStats();
  preloadSampleDataset();
});
