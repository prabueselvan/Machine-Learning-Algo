const MAX_CHARS = 5000;

const sourceSelect = document.getElementById("source-lang");
const targetSelect = document.getElementById("target-lang");
const inputText = document.getElementById("input-text");
const outputText = document.getElementById("output-text");
const translateBtn = document.getElementById("translate-btn");
const swapBtn = document.getElementById("swap-btn");
const clearBtn = document.getElementById("clear-btn");
const copyBtn = document.getElementById("copy-btn");
const charCount = document.getElementById("char-count");
const detectHint = document.getElementById("detect-hint");
const meta = document.getElementById("meta");
const errorBox = document.getElementById("error");
const diagnostics = document.getElementById("diagnostics");

const CHECK_LABELS = {
    non_empty: "Output not empty",
    no_residual_placeholder: "No leftover placeholders",
    no_repetition_loop: "No repetition loop",
    not_source_copy: "Not a copy of the source",
    target_script_ok: "Output in target language/script",
};

const STATUS_LABELS = {
    "ok": "confident",
    "mixed": "code-switched (mixed script)",
    "mixed-romanised": "code-switched (romanised)",
    "ambiguous": "low confidence",
    "unsupported": "unsupported",
    "empty": "empty",
};

// ---------------------------------------------------------------- languages
async function loadLanguages() {
    try {
        const res = await fetch("/api/languages");
        const data = await res.json();
        for (const lang of data.languages) {
            sourceSelect.add(new Option(lang, lang));
            targetSelect.add(new Option(lang, lang));
        }
        sourceSelect.value = "auto";
        targetSelect.value = "Tamil";
    } catch (err) {
        showError("Could not load languages. Is the Flask server running?");
    }
}

// ---------------------------------------------------------------- helpers
function showError(message) {
    errorBox.textContent = message;
}

function setLoading(isLoading) {
    translateBtn.disabled = isLoading;
    translateBtn.classList.toggle("loading", isLoading);
    translateBtn.querySelector(".btn-label").textContent = isLoading ? "Translating..." : "Translate";
}

function updateCharCount() {
    charCount.textContent = `${inputText.value.length} / ${MAX_CHARS}`;
}

function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
}

// ---------------------------------------------------------------- live detection hint
let detectTimer = null;
inputText.addEventListener("input", () => {
    updateCharCount();
    clearTimeout(detectTimer);
    if (sourceSelect.value !== "auto" || !inputText.value.trim()) {
        detectHint.textContent = "";
        return;
    }
    detectTimer = setTimeout(async () => {
        try {
            const res = await fetch("/api/detect", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: inputText.value }),
            });
            const d = await res.json();
            detectHint.textContent = d.name
                ? `Detected: ${d.name} (${STATUS_LABELS[d.status] || d.status})`
                : d.status === "unsupported" ? "Detected: unsupported language" : "";
            detectHint.classList.toggle("warn", d.status !== "ok");
        } catch (_) { /* hint is optional */ }
    }, 500);
});

sourceSelect.addEventListener("change", () => {
    if (sourceSelect.value !== "auto") detectHint.textContent = "";
    else inputText.dispatchEvent(new Event("input"));
});

// ---------------------------------------------------------------- diagnostics
function renderDiagnostics(data) {
    const d = data.diagnostics;

    // Detection
    const dl = document.getElementById("diag-detection");
    dl.replaceChildren();
    const rows = [
        ["Source used", `${data.source_language}${d.source_specified ? " (selected)" : " (auto-detected)"}`],
        ["Detected", d.detected_language || "—"],
        ["Status", STATUS_LABELS[d.detection_status] || d.detection_status],
        ["Confidence", d.detection_confidence != null ? d.detection_confidence.toFixed(2) : "—"],
        ["Method", d.detection_method || "—"],
    ];
    if (d.status === "same_language_passthrough") rows.push(["Note", "Source = target, text returned unchanged"]);
    for (const [k, v] of rows) {
        dl.append(el("dt", k), el("dd", v));
    }

    // Identifiers
    const chips = document.getElementById("diag-identifiers");
    chips.replaceChildren();
    const ids = d.protected_identifiers || [];
    if (ids.length === 0) chips.append(el("span", "None found", "small"));
    for (const id of ids) chips.append(el("code", id, "chip"));
    const idStatus = document.getElementById("diag-identifiers-status");
    if (ids.length) {
        idStatus.textContent = d.identifiers_ok
            ? `✓ All preserved (${d.attempts} attempt${d.attempts === 1 ? "" : "s"}, style ${d.placeholder_style})`
            : "✗ Some identifiers were not preserved — please review";
        idStatus.className = "small " + (d.identifiers_ok ? "ok" : "bad");
    } else {
        idStatus.textContent = "";
    }

    // Quality checks
    const ul = document.getElementById("diag-checks");
    ul.replaceChildren();
    for (const [key, label] of Object.entries(CHECK_LABELS)) {
        if (!(key in d.quality_checks)) continue;
        const passed = d.quality_checks[key];
        ul.append(el("li", `${passed ? "✓" : "✗"} ${label}`, passed ? "ok" : "bad"));
    }
    if (d.flag_unverified) ul.append(el("li", "⚠ Output flagged as unverified", "bad"));

    document.getElementById("diag-model-input").textContent = d.model_input || "(not translated)";
    diagnostics.hidden = false;
}

// ---------------------------------------------------------------- translate
async function translate() {
    showError("");
    const text = inputText.value.trim();

    if (!text) {
        showError("Please enter some text to translate.");
        return;
    }

    setLoading(true);
    outputText.value = "";
    meta.textContent = "";
    diagnostics.hidden = true;

    try {
        const res = await fetch("/api/translate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                text: text,
                source_language: sourceSelect.value === "auto" ? null : sourceSelect.value,
                target_language: targetSelect.value,
            }),
        });
        const data = await res.json();

        if (!res.ok) {
            showError(data.error || "Translation failed.");
            return;
        }

        outputText.value = data.translated_text;
        const d = data.diagnostics;
        meta.textContent = `${data.source_language} → ${data.target_language} · ${d.execution_time}s`;
        if (d.n_chunks > 1) meta.textContent += ` · ${d.n_chunks} chunks`;
        if (!d.success) showError("Warning: the output failed one or more quality checks — see details below.");
        renderDiagnostics(data);
    } catch (err) {
        showError("Network error: could not reach the server.");
    } finally {
        setLoading(false);
    }
}

translateBtn.addEventListener("click", translate);

inputText.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) translate();
});

swapBtn.addEventListener("click", () => {
    // With auto-detect, use the language the last translation actually came from
    const lastSource = meta.textContent.split(" → ")[0];
    const from = sourceSelect.value === "auto" ? lastSource : sourceSelect.value;
    if (!from || ![...targetSelect.options].some(o => o.value === from)) {
        showError("Translate once first, or pick a source language, before swapping.");
        return;
    }
    sourceSelect.value = targetSelect.value;
    targetSelect.value = from;
    if (outputText.value) {
        inputText.value = outputText.value;
        outputText.value = "";
        meta.textContent = "";
        diagnostics.hidden = true;
        updateCharCount();
    }
    detectHint.textContent = "";
});

clearBtn.addEventListener("click", () => {
    inputText.value = "";
    outputText.value = "";
    meta.textContent = "";
    detectHint.textContent = "";
    diagnostics.hidden = true;
    updateCharCount();
    showError("");
});

copyBtn.addEventListener("click", async () => {
    if (!outputText.value) return;
    await navigator.clipboard.writeText(outputText.value);
    copyBtn.textContent = "Copied!";
    setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
});

loadLanguages();
