"use strict";

// Build DOM nodes with textContent only: text from PDFs and from the model is never treated as HTML.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value; else node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, { credentials: "same-origin", ...options });
  if (response.status === 401) { window.location.href = "/login"; throw new Error("Please log in."); }
  let data = null;
  try { data = await response.json(); } catch (_) { /* no body */ }
  if (!response.ok) {
    const detail = data && data.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return data;
}

/* ---------------- Documents page ---------------- */
function initDocuments() {
  const tbody = document.querySelector("#doc-table tbody");
  const empty = document.getElementById("doc-empty");
  const message = document.getElementById("upload-message");
  const form = document.getElementById("upload-form");
  const input = document.getElementById("file-input");
  const button = document.getElementById("upload-button");
  let timer = null;

  function render(docs) {
    tbody.replaceChildren();
    empty.hidden = docs.length > 0;
    for (const d of docs) {
      const remove = el("button", { class: "danger", type: "button" }, "Delete");
      remove.disabled = d.status === "queued" || d.status === "processing";
      remove.addEventListener("click", async () => {
        if (!confirm(`Delete "${d.filename}" and its indexed chunks?`)) return;
        try { await api(`/api/documents/${d.id}`, { method: "DELETE" }); } catch (e) { message.textContent = e.message; }
        refresh();
      });
      const status = el("span", { class: `badge ${d.status}` }, d.status.replace("_", " "));
      const cell = el("td", {}, status);
      if (d.detail) cell.append(el("div", { class: "muted" }, d.detail));
      tbody.append(el("tr", {}, el("td", {}, d.filename), cell,
                      el("td", {}, String(d.pages || "")), el("td", {}, String(d.chunks || "")),
                      el("td", {}, remove)));
    }
  }

  async function refresh() {
    clearTimeout(timer);
    try {
      const docs = await api("/api/documents");
      render(docs);
      if (docs.some(d => d.status === "queued" || d.status === "processing")) timer = setTimeout(refresh, 2000);
    } catch (e) { message.textContent = e.message; }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    button.disabled = true;
    const problems = [];
    for (const file of input.files) {
      const body = new FormData();
      body.append("file", file);
      message.textContent = `Uploading ${file.name}...`;
      try { await api("/api/documents", { method: "POST", body }); }
      catch (e) { problems.push(`${file.name}: ${e.message}`); }
    }
    message.textContent = problems.length ? problems.join("  |  ") : "Uploaded. Processing in the background.";
    input.value = "";
    button.disabled = false;
    refresh();
  });

  refresh();
}

/* ---------------- Ask page ---------------- */
function citedText(container, text) {
  container.replaceChildren();
  for (const part of text.split(/(\[\d+\])/)) {
    const m = part.match(/^\[(\d+)\]$/);
    if (m) container.append(el("a", { class: "cite", href: `#chunk-${m[1]}` }, part));
    else container.append(part);
  }
}

function metricRows(tbody, rows) {
  tbody.replaceChildren();
  for (const [label, value] of rows) {
    tbody.append(el("tr", {}, el("th", {}, label), el("td", {}, value === null || value === undefined ? "n/a" : String(value))));
  }
}

function initAsk() {
  const form = document.getElementById("ask-form");
  const question = document.getElementById("question");
  const button = document.getElementById("ask-button");
  const message = document.getElementById("ask-message");
  const result = document.getElementById("result");

  function show(data) {
    result.hidden = false;
    const badge = document.getElementById("status-badge");
    badge.className = `badge ${data.status}`;
    badge.textContent = data.status;
    citedText(document.getElementById("answer-text"), data.answer || "");
    const notes = [];
    if (data.refusal_reason && data.status !== "blocked") notes.push(`Reason: ${data.refusal_reason}`);
    if (data.rewritten_query) notes.push(`Search query was rewritten to: ${data.rewritten_query}`);
    document.getElementById("answer-note").textContent = notes.join("  ");

    const chunks = document.getElementById("chunks");
    chunks.replaceChildren();
    if (!data.chunks.length) chunks.append(el("p", { class: "muted" }, "No chunks were retrieved for this question."));
    for (const c of data.chunks) {
      const head = el("div", { class: "chunk-head" },
        el("strong", {}, `[${c.number}]`), el("span", {}, `${c.source}, page ${c.page}`),
        el("span", { class: "muted" }, c.cited ? "cited in the answer" : "not cited"),
        el("span", { class: "muted" }, `rerank ${c.rerank_score}`));
      const body = el("details", {}, el("summary", {}, c.text.slice(0, 160).replace(/\s+/g, " ") + (c.text.length > 160 ? "..." : "")),
                      el("p", { class: "chunk-text" }, c.text));
      chunks.append(el("div", { class: `chunk${c.cited ? " cited" : ""}`, id: `chunk-${c.number}` },
        head, el("div", { class: "chunk-meta" }, `chunk_id: ${c.chunk_id}`), body));
    }

    const m = data.metrics || {};
    const t = data.true_metrics;
    const judged = m.faithfulness !== null && m.faithfulness !== undefined;
    const hasChunks = data.chunks.length > 0;
    document.getElementById("metric-wrap").hidden = !hasChunks;
    const note = document.getElementById("metric-note");
    if (!hasChunks) {
      note.textContent = "No chunks were retrieved for this question, so there is nothing to measure.";
    } else {
      // true value if this is a hand-labelled question, otherwise a label-free estimate
      const pick = (trueKey, estimate) => t
        ? [t[trueKey], "true"]
        : [estimate, estimate === null || estimate === undefined ? "n/a" : "estimate"];
      const rows = [
        ["Precision@5", ...pick("precision@5", m.precision_estimate),
         "Share of the 5 shown chunks that are relevant."],
        ["Recall@5", ...pick("recall@5", m.recall_estimate),
         "Share of all relevant passages that reached the top 5."],
        ["Hit@5", ...pick("hit@5", m.hit === undefined ? null : (m.hit ? 1 : 0)),
         "1 if at least one relevant chunk is in the top 5."],
        ["MRR", ...pick("mrr", m.mrr_estimate),
         "1 / rank of the first relevant chunk (1 = it is first)."],
        ["Faithfulness", judged ? m.faithfulness : null, judged ? "LLM judge" : "n/a",
         "Share of the answer's claims that the chunks support."],
        ["Answer relevance", judged ? m.answer_relevance : null, judged ? "LLM judge" : "n/a",
         "How well the answer addresses the question (0 to 1)."],
      ];
      const body = document.getElementById("metric-table");
      body.replaceChildren();
      for (const [label, value, basis, meaning] of rows) {
        body.append(el("tr", {}, el("td", {}, label),
          el("td", {}, value === null || value === undefined ? "n/a" : String(value)),
          el("td", { class: `basis ${basis.replace(/\W+/g, "-")}` }, basis),
          el("td", { class: "muted" }, meaning)));
      }
      note.textContent = t
        ? "Precision, recall, hit and MRR are true values: this question has hand-labelled correct chunks."
        : "Precision, recall, hit and MRR are estimates: a chunk counts as relevant when its rerank " +
          "logit reaches " + data.relevance_threshold + ". True values need an answer key; they are " +
          "in evaluation.csv for the labelled questions.";
      metricRows(document.getElementById("detail-metrics"), [
        ["Chunks retrieved", m.chunks_retrieved],
        ["Chunks cited in the answer", m.chunks_cited],
        ["Chunks above the relevance threshold", m.chunks_above_relevance_threshold],
        ["Candidates scored by the reranker", m.candidates_scored],
        ["Top rerank score (0 to 1)", m.top_rerank_score],
      ]);
      if (data.status === "answered" && !judged)
        note.textContent += " Faithfulness and relevance are n/a because the grounding check is switched off.";
    }
    result.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    button.disabled = true;
    message.textContent = "Searching and answering. This can take 10-30 seconds...";
    try {
      const data = await api("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" },
                                           body: JSON.stringify({ question: question.value }) });
      message.textContent = "";
      show(data);
    } catch (e) { message.textContent = e.message; }
    button.disabled = false;
  });
}

const page = document.body.dataset.page;
if (page === "documents") initDocuments();
if (page === "ask") initAsk();
