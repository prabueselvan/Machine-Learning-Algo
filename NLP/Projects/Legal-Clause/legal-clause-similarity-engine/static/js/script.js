"use strict";

const form = document.querySelector("#search-form");
const queryInput = document.querySelector("#query");
const clauseTypeSelect = document.querySelector("#clause-type");
const topKSelect = document.querySelector("#top-k");
const submitButton = document.querySelector("#submit-button");
const buttonLabel = submitButton.querySelector(".button-label");
const resultsSection = document.querySelector("#results-section");
const resultsTitle = document.querySelector("#results-title");
const resultCount = document.querySelector("#result-count");
const resultFilter = document.querySelector("#result-filter");
const statusMessage = document.querySelector("#status-message");
const resultsList = document.querySelector("#results-list");
const libraryCount = document.querySelector("#library-count");
const libraryStatus = document.querySelector("#library-status");
const suggestions = document.querySelectorAll(".suggestion-chip");

function normalizeType(type) {
  return type.toLocaleLowerCase().replace(/[-_]+/g, " ").trim();
}

async function loadLibraryInfo() {
  try {
    const response = await fetch("/clause-types");
    if (!response.ok) {
      throw new Error("Could not load clause categories.");
    }

    const library = await response.json();
    libraryCount.textContent = Number(library.clause_count).toLocaleString();

    for (const clauseType of library.clause_types) {
      const option = document.createElement("option");
      option.value = clauseType.name;
      option.textContent = clauseType.name;
      clauseTypeSelect.append(option);
    }

    for (const chip of suggestions) {
      const match = library.clause_types.find(
        (type) => normalizeType(type.name) === chip.dataset.type,
      );
      if (match) {
        chip.dataset.clauseType = match.name;
      }
    }
  } catch (error) {
    libraryCount.textContent = "your indexed";
    libraryStatus.textContent =
      error instanceof Error ? error.message : "Could not load clause categories.";
    libraryStatus.hidden = false;
  }
}

function showStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("is-error", isError);
  statusMessage.hidden = false;
}

function renderResults(results) {
  resultsList.replaceChildren();

  for (const [index, result] of results.entries()) {
    const item = document.createElement("li");
    item.className = "result-card";
    item.style.animationDelay = `${Math.min(index * 45, 250)}ms`;

    const rank = document.createElement("span");
    rank.className = "result-rank";
    rank.textContent = `#${index + 1}`;

    const meta = document.createElement("div");
    meta.className = "result-meta";

    const type = document.createElement("span");
    type.className = "clause-type";
    type.textContent = result.clause_type || "Uncategorized";

    const score = document.createElement("span");
    score.className = "similarity";
    score.textContent = `${(result.similarity_score * 100).toFixed(1)}% match`;

    const clause = document.createElement("p");
    clause.className = "clause-text";
    clause.textContent = result.clause_text;

    meta.append(type, rank);
    item.append(meta, clause, score);
    resultsList.append(item);
  }
}

for (const chip of suggestions) {
  chip.addEventListener("click", () => {
    queryInput.value = chip.dataset.query;
    clauseTypeSelect.value = chip.dataset.clauseType || "";
    queryInput.focus();
    queryInput.setCustomValidity("");
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const query = queryInput.value.trim();
  if (!query) {
    queryInput.setCustomValidity("Enter a clause or provision to search.");
    queryInput.reportValidity();
    return;
  }
  queryInput.setCustomValidity("");

  submitButton.disabled = true;
  buttonLabel.textContent = "Searching...";
  resultsSection.hidden = false;
  resultsTitle.textContent = "Searching the clause library...";
  resultFilter.textContent = clauseTypeSelect.selectedOptions[0].textContent;
  resultCount.textContent = "";
  resultCount.hidden = true;
  resultsList.replaceChildren();
  showStatus("Comparing your clause with the trained library...");

  try {
    const response = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topKSelect.value),
        clause_type: clauseTypeSelect.value || null,
      }),
    });

    const payload = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(payload.detail)
        ? payload.detail.map((error) => error.msg).join(" ")
        : payload.detail;
      throw new Error(detail || "The search request could not be completed.");
    }

    resultsTitle.textContent = `Top ${topKSelect.value} matches`;
    resultFilter.textContent = clauseTypeSelect.selectedOptions[0].textContent;
    resultCount.textContent = `${payload.count} ${payload.count === 1 ? "match" : "matches"}`;
    resultCount.hidden = false;
    statusMessage.hidden = true;

    if (payload.results.length === 0) {
      showStatus(
        "No matches found. Try adding more detail or using different legal terms.",
      );
      return;
    }

    renderResults(payload.results);
  } catch (error) {
    resultsTitle.textContent = "Search unavailable";
    showStatus(
      error instanceof Error
        ? error.message
        : "Something went wrong while searching. Please try again.",
      true,
    );
  } finally {
    submitButton.disabled = false;
    buttonLabel.textContent = "Find similar clauses";
  }
});

void loadLibraryInfo();

queryInput.addEventListener("input", () => {
  queryInput.setCustomValidity("");
});