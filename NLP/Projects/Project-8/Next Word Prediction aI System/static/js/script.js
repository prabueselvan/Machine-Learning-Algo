"use strict";

const input = document.getElementById("inputText");
const predictButton = document.getElementById("predictButton");
const generateTextButton = document.getElementById("generateTextButton");
const compareButton = document.getElementById("compareButton");
const errorBox = document.getElementById("inputError");
const resultsEmpty = document.getElementById("resultsEmpty");
const predictionResult = document.getElementById("predictionResult");
const comparisonOutput = document.getElementById("comparisonOutput");
const topKInput = document.getElementById("topK");
const numWordsInput = document.getElementById("numWords");
const generateContinuation = document.getElementById("generateContinuation");
let selectedModel = "rnn";
let comparisonChart = null;

function updateCounter() {
  const words = input.value.trim().match(/\S+/g) || [];
  document.getElementById("wordCount").textContent = `${words.length} ${words.length === 1 ? "word" : "words"}`;
  document.getElementById("charCount").textContent = `${input.value.length.toLocaleString()} / 2,000`;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function clearError() {
  errorBox.textContent = "";
  errorBox.hidden = true;
}

function readCount(control, minimum, maximum, label) {
  const value = control.valueAsNumber;
  if (!Number.isInteger(value) || value < minimum || value > maximum) {
    showError(`${label} must be a whole number between ${minimum} and ${maximum}.`);
    control.focus();
    return null;
  }
  return value;
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  const text = button.querySelector("span");
  button.dataset.originalLabel ||= text.textContent;
  text.textContent = busy ? label : button.dataset.originalLabel;
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request could not be completed.");
  return data;
}

function makePredictionItem(prediction, index) {
  const item = document.createElement("div");
  item.className = `prediction-item${index === 0 ? " top-result" : ""}`;
  const head = document.createElement("div");
  head.className = "prediction-item-head";
  const rank = document.createElement("span");
  rank.className = "rank-number";
  rank.textContent = String(index + 1).padStart(2, "0");
  const word = document.createElement("span");
  word.className = "prediction-word";
  word.textContent = prediction.display;
  word.title = prediction.raw_token || prediction.display;
  const probability = document.createElement("span");
  probability.className = "probability";
  probability.textContent = `${Number(prediction.probability).toFixed(2)}%`;
  head.append(rank, word, probability);
  const progress = document.createElement("div");
  progress.className = "progress";
  progress.setAttribute("role", "progressbar");
  progress.setAttribute("aria-label", `${prediction.display} probability`);
  progress.setAttribute("aria-valuenow", String(prediction.probability));
  progress.setAttribute("aria-valuemin", "0");
  progress.setAttribute("aria-valuemax", "100");
  const bar = document.createElement("div");
  bar.className = "progress-bar";
  bar.style.width = `${Math.max(0, Math.min(100, Number(prediction.probability)))}%`;
  progress.append(bar);
  item.append(head, progress);
  return item;
}

function renderPrediction(result) {
  resultsEmpty.hidden = true;
  predictionResult.hidden = false;
  predictionResult.replaceChildren();
  const card = document.createElement("article");
  card.className = "prediction-card";
  const header = document.createElement("div");
  header.className = "prediction-header";
  const titleGroup = document.createElement("div");
  const title = document.createElement("h3");
  title.className = "prediction-title";
  title.textContent = `Top ${result.top_predictions.length} predictions`;
  const context = document.createElement("p");
  context.className = "prediction-context";
  context.textContent = `Input: “${result.input}”`;
  titleGroup.append(title, context);
  const badge = document.createElement("span");
  badge.className = "model-badge";
  badge.textContent = result.model_label;
  header.append(titleGroup, badge);
  const list = document.createElement("div");
  list.className = "prediction-list";
  result.top_predictions.forEach((prediction, index) => list.append(makePredictionItem(prediction, index)));
  const note = document.createElement("p");
  note.className = "result-note";
  note.textContent = result.token_note;
  card.append(header, list, note);
  if (result.continuation !== undefined) {
    const continuation = document.createElement("div");
    continuation.className = "continuation-box";
    const label = document.createElement("span");
    label.textContent = `GENERATED CONTINUATION · ${result.continuation_words} OF ${result.continuation_requested_words} WORDS`;
    const text = document.createElement("p");
    text.textContent = result.continuation || "No continuation was generated.";
    continuation.append(label, text);
    card.append(continuation);
  }
  predictionResult.append(card);
}

function renderGeneratedText(result) {
  resultsEmpty.hidden = true;
  predictionResult.hidden = false;
  predictionResult.replaceChildren();

  const card = document.createElement("article");
  card.className = "prediction-card";
  const header = document.createElement("div");
  header.className = "prediction-header";
  const titleGroup = document.createElement("div");
  const title = document.createElement("h3");
  title.className = "prediction-title";
  title.textContent = "Generated text";
  const context = document.createElement("p");
  context.className = "prediction-context";
  context.textContent = `Input: “${result.input}”`;
  titleGroup.append(title, context);

  const badge = document.createElement("span");
  badge.className = "model-badge";
  badge.textContent = result.model_label;
  header.append(titleGroup, badge);

  const continuation = document.createElement("div");
  continuation.className = "continuation-box";
  const label = document.createElement("span");
  label.textContent = `GENERATED CONTINUATION · ${result.generated_words} OF ${result.requested_words} WORDS`;
  const text = document.createElement("p");
  text.textContent = result.continuation || "The model did not generate any words.";
  continuation.append(label, text);

  const note = document.createElement("p");
  note.className = "result-note";
  note.textContent = result.token_note;
  card.append(header, continuation, note);
  predictionResult.append(card);
}

function renderComparison(result) {
  if (comparisonChart) {
    comparisonChart.destroy();
    comparisonChart = null;
  }
  comparisonOutput.replaceChildren();
  const names = ["rnn", "lstm", "gru", "distilgpt2"];
  const models = result.models;
  const grid = document.createElement("div");
  grid.className = "comparison-results";
  const labels = [];
  const words = [];
  const values = [];
  names.forEach((name) => {
    const model = models[name];
    const top = model.top_predictions[0];
    const column = document.createElement("article");
    column.className = "comparison-model";
    const label = document.createElement("span");
    label.className = "comparison-model-label";
    label.textContent = model.model_label.toUpperCase();
    const word = document.createElement("p");
    word.className = "comparison-word";
    word.textContent = top.display;
    const probability = document.createElement("span");
    probability.className = "comparison-probability";
    probability.textContent = `${Number(top.probability).toFixed(2)}% top-token probability`;
    const predictionList = document.createElement("ol");
    predictionList.className = "comparison-predictions";
    model.top_predictions.forEach((prediction, index) => {
      const item = document.createElement("li");
      const rank = document.createElement("span");
      rank.className = "comparison-rank";
      rank.textContent = String(index + 1).padStart(2, "0");
      const token = document.createElement("span");
      token.className = "comparison-token";
      token.textContent = prediction.display;
      token.title = prediction.raw_token || prediction.display;
      const score = document.createElement("span");
      score.className = "comparison-score";
      score.textContent = `${Number(prediction.probability).toFixed(2)}%`;
      item.append(rank, token, score);
      predictionList.append(item);
    });
    column.append(label, word, predictionList, probability);
    grid.append(column);
    labels.push(model.model_label);
    words.push(top.display);
    values.push(Number(top.probability));
  });
  const chartWrap = document.createElement("div");
  chartWrap.className = "comparison-chart-wrap";
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", "Top prediction probabilities by model");
  chartWrap.append(canvas);
  const note = document.createElement("div");
  note.className = "comparison-note";
  note.textContent = result.probability_note;
  comparisonOutput.append(grid, chartWrap, note);
  if (typeof Chart !== "undefined") {
    comparisonChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: labels.map((label, index) => `${label}: ${words[index]}`),
        datasets: [{
          data: values,
          backgroundColor: ["#8b75ed", "#59bea7", "#e7a064", "#6e91df"],
          borderRadius: 6,
          maxBarThickness: 45,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          x: { beginAtZero: true, max: 100, ticks: { callback: (value) => `${value}%` } },
          y: { grid: { display: false } },
        },
      },
    });
  }
}

input.addEventListener("input", updateCounter);
document.querySelectorAll(".model-card").forEach((card) => {
  card.addEventListener("click", () => {
    document.querySelectorAll(".model-card").forEach((other) => {
      const selected = other === card;
      other.classList.toggle("selected", selected);
      other.setAttribute("aria-pressed", String(selected));
    });
    selectedModel = card.dataset.model;
    clearError();
  });
});
document.querySelectorAll(".sample-chip").forEach((button) => {
  button.addEventListener("click", () => {
    input.value = button.dataset.sample;
    updateCounter();
    clearError();
    input.focus();
  });
});
document.getElementById("clearButton").addEventListener("click", () => {
  input.value = "";
  updateCounter();
  clearError();
  input.focus();
});

generateContinuation.addEventListener("change", clearError);

generateTextButton.addEventListener("click", async () => {
  clearError();
  if (!input.value.trim()) {
    showError("Enter some text before generating a continuation.");
    input.focus();
    return;
  }
  const numWords = readCount(numWordsInput, 1, 50, "Words to generate");
  if (numWords === null) return;

  setBusy(generateTextButton, true, "Generating…");
  try {
    const result = await postJson("/generate", {
      text: input.value,
      model: selectedModel,
      num_words: numWords,
    });
    renderGeneratedText(result);
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(generateTextButton, false);
  }
});

predictButton.addEventListener("click", async () => {
  clearError();
  if (!input.value.trim()) {
    showError("Enter some text before predicting.");
    input.focus();
    return;
  }
  const topK = readCount(topKInput, 1, 20, "Top predictions");
  if (topK === null) return;
  const numWords = readCount(numWordsInput, 1, 50, "Words to generate");
  if (numWords === null) return;
  setBusy(predictButton, true, "Predicting…");
  try {
    const result = await postJson("/predict", {
      text: input.value,
      model: selectedModel,
      top_k: topK,
      include_continuation: generateContinuation.checked,
      num_words: numWords,
    });
    renderPrediction(result);
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(predictButton, false);
  }
});

compareButton.addEventListener("click", async () => {
  clearError();
  if (!input.value.trim()) {
    showError("Enter some text before comparing models.");
    input.focus();
    return;
  }
  const topK = readCount(topKInput, 1, 20, "Top predictions");
  if (topK === null) return;
  setBusy(compareButton, true, "Comparing…");
  try {
    renderComparison(await postJson("/compare", { text: input.value, top_k: topK }));
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(compareButton, false);
  }
});

updateCounter();
