"use strict";

const elements = {
  checkButton: document.querySelector("#check-button"),
  checkStatus: document.querySelector("#check-status"),
  lastSuccess: document.querySelector("#last-success-time"),
  findingCount: document.querySelector("#finding-count"),
  wallCount: document.querySelector("#wall-count"),
  completeness: document.querySelector("#completeness-badge"),
  findingsList: document.querySelector("#findings-list"),
  conversation: document.querySelector("#conversation"),
  modelSelect: document.querySelector("#model-select"),
  modelStatus: document.querySelector("#model-status"),
  onlineConfirmation: document.querySelector("#online-confirmation"),
  syntheticConfirmation: document.querySelector("#synthetic-confirmation"),
  refreshModels: document.querySelector("#refresh-models"),
  questionForm: document.querySelector("#question-form"),
  question: document.querySelector("#question-input"),
  questionHint: document.querySelector("#question-hint"),
  sendButton: document.querySelector("#send-button"),
};

let currentState = null;
let currentReportTime = null;
let questionPending = false;

async function requestJson(path, options = {}) {
  const response = await fetch(path, {
    cache: "no-store",
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("The local interface returned an unreadable response.");
  }
  if (!response.ok) {
    const error = new Error(data.error || `Request failed (${response.status}).`);
    error.data = data;
    error.status = response.status;
    throw error;
  }
  return data;
}

function setStatus(message, kind = "") {
  elements.checkStatus.textContent = message;
  elements.checkStatus.className = `status-banner${kind ? ` is-${kind}` : ""}`;
}

function formatTime(value) {
  if (!value) return "Not checked yet";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function formatMeasurement(value, unit) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return `${value} ${unit}`;
  const places = unit === "degrees" ? 4 : 6;
  const fixed = numeric.toFixed(places);
  return `${fixed.replace(/\.?0+$/, "") || "0"} ${unit}`;
}

function appendWallChips(container, finding) {
  for (const wall of finding.walls || []) {
    const chip = document.createElement("span");
    chip.className = "wall-chip";
    const displayId = wall.display_id || "Wall";
    const shortGuid = String(wall.guid || "").slice(0, 8);
    chip.textContent = `${displayId} · ${shortGuid}`;
    chip.title = wall.guid || "";
    container.append(chip);
  }
}

function findingTitle(finding) {
  const titles = {
    endpoint_reference_line_length: "Reference-line length",
    wall_height: "Wall height",
    smaller_junction_angle: "Connected-wall angle",
    wall_end: finding.reason === "reference line ends inside wall"
      ? "Wall end inside target wall"
      : "Wall end close to target wall",
  };
  return titles[finding.finding_type] || finding.finding_type;
}

function findingMeasurement(finding) {
  const measurements = finding.measurements || {};
  if (finding.finding_type === "wall_end") {
    if (finding.reason === "reference line ends inside wall") {
      const depth = measurements.penetration_depth;
      const remaining = measurements.remaining_to_far_face;
      const thickness = measurements.wall_thickness_used;
      if (!depth || !remaining || !thickness) {
        return "Penetration measurement unavailable";
      }
      return (
        `${formatMeasurement(depth.value, depth.unit)} penetration · ` +
        `${formatMeasurement(remaining.value, remaining.unit)} remaining · ` +
        `${formatMeasurement(thickness.value, thickness.unit)} wall thickness`
      );
    }
    const distance = measurements.distance_to_nearest_face;
    const threshold = measurements.close_threshold;
    const distanceText = distance
      ? `${formatMeasurement(distance.value, distance.unit)} from target face`
      : "Face distance unavailable";
    return threshold
      ? `${distanceText} · threshold ${formatMeasurement(threshold.value, threshold.unit)}`
      : distanceText;
  }
  return formatMeasurement(measurements.value, measurements.unit);
}

function createFindingCard(finding) {
  const card = document.createElement("article");
  card.className = "finding-card";

  const top = document.createElement("div");
  top.className = "finding-card-top";
  const title = document.createElement("h3");
  title.className = "finding-title";
  title.textContent = findingTitle(finding);
  const label = document.createElement("span");
  label.className = "review-label";
  label.textContent = "Needs review";
  top.append(title, label);

  const measurement = document.createElement("p");
  measurement.className = "finding-measurement";
  measurement.textContent = findingMeasurement(finding);

  const reason = document.createElement("p");
  reason.className = "finding-reason";
  reason.textContent = finding.reason || "Python marked this finding needs review.";

  const walls = document.createElement("div");
  walls.className = "finding-walls";
  appendWallChips(walls, finding);
  card.append(top, measurement, reason, walls);
  return card;
}

function clearCurrentReport() {
  currentState = null;
  currentReportTime = null;
  elements.findingCount.textContent = "—";
  elements.wallCount.textContent = "—";
  elements.completeness.hidden = true;
  elements.findingsList.replaceChildren();
  const empty = document.createElement("div");
  empty.className = "empty-state";
  const icon = document.createElement("span");
  icon.className = "empty-icon";
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = "⌁";
  const message = document.createElement("p");
  message.textContent = "No current report. Run a fresh model check.";
  empty.append(icon, message);
  elements.findingsList.append(empty);
  elements.question.disabled = true;
  elements.sendButton.disabled = true;
  elements.questionHint.textContent = "Check the current model before asking.";
}

function renderState(state) {
  elements.lastSuccess.textContent = formatTime(state.last_successful_check);
  if (!state.report || !state.report_time) {
    clearCurrentReport();
    return;
  }
  currentState = state;
  currentReportTime = state.report_time;
  const report = state.report;
  elements.findingCount.textContent = String(report.finding_count);
  elements.wallCount.textContent = String(
    Object.keys(report.overview_by_wall_guid || {}).length,
  );
  elements.completeness.hidden = false;
  elements.completeness.textContent = report.completeness.complete
    ? "Complete"
    : "Incomplete";
  elements.completeness.className = report.completeness.complete
    ? "completeness-badge"
    : "completeness-badge is-incomplete";

  elements.findingsList.replaceChildren();
  if (!report.findings.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    const message = document.createElement("p");
    message.textContent = "This check returned no findings that need review.";
    empty.append(message);
    elements.findingsList.append(empty);
  } else {
    for (const finding of report.findings) {
      elements.findingsList.append(createFindingCard(finding));
    }
  }
  elements.question.disabled = false;
  elements.questionHint.textContent =
    `Answers will use the report from ${formatTime(currentReportTime)}.`;
  updateSendButton();
}

function appendMessage(role, text, metadata = []) {
  const message = document.createElement("article");
  message.className = `chat-message is-${role}`;
  if (metadata.length) {
    const meta = document.createElement("div");
    meta.className = "chat-message-meta";
    for (const item of metadata) {
      const label = document.createElement("span");
      label.textContent = item;
      meta.append(label);
    }
    message.append(meta);
  }
  const body = document.createElement("p");
  body.className = "chat-message-body";
  body.textContent = text;
  message.append(body);
  elements.conversation.append(message);
  elements.conversation.scrollTop = elements.conversation.scrollHeight;
  return message;
}

function updateSendButton() {
  const isOnline = elements.modelSelect.value.startsWith("online:");
  elements.sendButton.disabled =
    !currentState || !currentState.report || questionPending ||
    !elements.question.value.trim() || !elements.modelSelect.value ||
    (isOnline && !elements.syntheticConfirmation.checked);
  elements.onlineConfirmation.hidden = !isOnline;
}

async function refreshModels() {
  elements.refreshModels.disabled = true;
  elements.modelStatus.textContent = "Checking LM Studio for loaded models…";
  try {
    const result = await requestJson("/api/models");
    const previousValue = elements.modelSelect.value;
    elements.modelSelect.replaceChildren();
    const enabledValues = [];
    if (result.models.length) {
      for (const modelId of result.models) {
        const option = document.createElement("option");
        option.value = modelId;
        option.textContent = `Local · ${modelId}`;
        elements.modelSelect.append(option);
        enabledValues.push(modelId);
      }
      elements.modelStatus.textContent =
        "Local models are read from LM Studio. Changing the selection sends nothing.";
    } else {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "Local model unavailable";
      option.disabled = true;
      elements.modelSelect.append(option);
    }
    for (const provider of ["claude", "groq"]) {
      const config = result.online_providers?.[provider] || {};
      const option = document.createElement("option");
      option.value = `online:${provider}`;
      option.disabled = config.enabled !== true;
      option.textContent = config.enabled
        ? `${provider === "claude" ? "Claude" : "Groq"} · ${config.model_name} · Online comparison`
        : `${provider === "claude" ? "Claude" : "Groq"} · Setup needed`;
      elements.modelSelect.append(option);
      if (!option.disabled) enabledValues.push(option.value);
    }
    if (enabledValues.includes(previousValue)) {
      elements.modelSelect.value = previousValue;
    } else {
      elements.modelSelect.value = enabledValues[0] || "";
    }
    if (!result.models.length) {
      elements.modelStatus.textContent =
        result.message || "No local model is available. Start LM Studio and load a model.";
    }
  } catch (error) {
    elements.modelStatus.textContent =
      error.message || "Could not read the LM Studio model list.";
  } finally {
    elements.refreshModels.disabled = false;
    updateSendButton();
  }
}

async function checkCurrentModel() {
  elements.checkButton.disabled = true;
  elements.syntheticConfirmation.checked = false;
  clearCurrentReport();
  setStatus("Checking the current Archicad model…", "busy");
  try {
    const state = await requestJson("/api/check", {
      method: "POST",
      body: JSON.stringify({}),
    });
    renderState(state);
    setStatus(
      `${state.finding_count} unique finding(s) loaded. ` +
      `Report completeness: ${state.report.completeness.complete ? "complete" : "incomplete"}.`,
    );
  } catch (error) {
    const failedState = error.data || {};
    elements.lastSuccess.textContent = formatTime(
      failedState.last_successful_check,
    );
    clearCurrentReport();
    setStatus(
      `The current model could not be checked. ${error.message}`,
      "error",
    );
  } finally {
    elements.checkButton.disabled = false;
  }
}

async function submitQuestion(event) {
  event.preventDefault();
  if (!currentState || !currentState.report || questionPending) return;
  const question = elements.question.value.trim();
  const modelId = elements.modelSelect.value;
  if (!question || !modelId) return;
  const syntheticConfirmation = elements.syntheticConfirmation.checked;
  const isOnline = modelId.startsWith("online:");
  const selectedLabel =
    elements.modelSelect.selectedOptions[0]?.textContent || modelId;

  appendMessage("user", question);
  elements.question.value = "";
  elements.syntheticConfirmation.checked = false;
  questionPending = true;
  updateSendButton();
  const waiting = appendMessage(
    "assistant",
    isOnline ? "Waiting for the online model…" : "Waiting for the local model…",
    [selectedLabel],
  );
  setStatus("The model is preparing an answer from the current report…", "busy");
  try {
    const result = await requestJson("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        model_id: modelId,
        question,
        synthetic_confirmation: syntheticConfirmation,
      }),
    });
    waiting.remove();
    const modelLabel = result.provider === "local"
      ? `Local · ${result.model_name}`
      : `${result.provider === "claude" ? "Claude" : "Groq"} · ${result.model_name} · Online comparison`;
    appendMessage(
      "assistant",
      result.answer,
      [
        modelLabel,
        `Report · ${formatTime(result.report_time)}`,
        result.disclaimer,
      ],
    );
    setStatus("Answer received. Measurements and findings remain Python-authored.");
  } catch (error) {
    waiting.remove();
    appendMessage("assistant", error.message || "The local model did not respond.");
    setStatus(error.message || "The local model did not respond.", "error");
  } finally {
    questionPending = false;
    updateSendButton();
  }
}

elements.checkButton.addEventListener("click", checkCurrentModel);
elements.refreshModels.addEventListener("click", refreshModels);
elements.question.addEventListener("input", updateSendButton);
elements.modelSelect.addEventListener("change", () => {
  elements.syntheticConfirmation.checked = false;
  updateSendButton();
});
elements.syntheticConfirmation.addEventListener("change", updateSendButton);
elements.questionForm.addEventListener("submit", submitQuestion);

async function initialize() {
  clearCurrentReport();
  try {
    renderState(await requestJson("/api/state"));
  } catch (error) {
    setStatus(error.message || "Could not read the local interface state.", "error");
  }
  await refreshModels();
}

initialize();
