const form = document.querySelector("#upload-form");
const input = document.querySelector("#images");
const fileList = document.querySelector("#file-list");
const submitButton = document.querySelector("#submit-button");
const message = document.querySelector("#message");
const jobPanel = document.querySelector("#job-panel");
const jobStatus = document.querySelector("#job-status");
const jobIdElement = document.querySelector("#job-id");
const jobError = document.querySelector("#job-error");
const jobIndicator = document.querySelector("#job-indicator");
const resultsElement = document.querySelector("#results");

const terminalStates = new Set(["completed", "failed", "crashed", "cancelled"]);
const stateLabels = {
  submitted: "Задача отправлена",
  scheduled: "В очереди",
  pending: "Ожидает запуска",
  running: "Обработка фотографий",
  completed: "Обработка завершена",
  failed: "Ошибка обработки",
  crashed: "Ошибка запуска",
  cancelled: "Задача отменена",
};

function formatBytes(bytes) {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} КБ`
    : `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
}

input.addEventListener("change", () => {
  fileList.replaceChildren();
  for (const file of input.files) {
    const item = document.createElement("li");
    const name = document.createElement("span");
    const size = document.createElement("span");
    name.textContent = file.name;
    size.textContent = formatBytes(file.size);
    item.append(name, size);
    fileList.append(item);
  }
});

function renderResults(report) {
  resultsElement.replaceChildren();
  for (const result of report.results ?? []) {
    const card = document.createElement("article");
    card.className = "result-card";

    const title = document.createElement("h3");
    title.textContent = result.image;
    card.append(title);

    const orientation = document.createElement("p");
    orientation.className = "result-meta";
    const front = result.orientation?.front;
    const right = result.orientation?.right;
    orientation.textContent = [
      front === null ? "Перед не определён" : front ? "Передняя часть" : "Задняя часть",
      right === null ? "сторона не определена" : right ? "правый ракурс" : "левый ракурс",
    ].join(" · ");
    card.append(orientation);

    const images = document.createElement("div");
    images.className = "result-images";
    for (const [kind, label] of [
      ["report", "Сводка"],
      ["boxes", "Детали"],
      ["masks", "Маски"],
      ["coverage", "Развертка с покрытием"],
    ]) {
      const url = result.artifacts?.[kind];
      if (!url) continue;
      const figure = document.createElement("figure");
      const image = document.createElement("img");
      image.src = url;
      image.alt = `${label}: ${result.image}`;
      image.loading = "lazy";
      figure.append(image);
      images.append(figure);
    }
    card.append(images);

    const detections = document.createElement("ul");
    detections.className = "detection-list";
    for (const detection of result.detections ?? []) {
      const item = document.createElement("li");
      item.textContent = `${detection.class} · ${(detection.confidence * 100).toFixed(0)}%`;
      detections.append(item);
    }
    if (detections.childElementCount) card.append(detections);
    resultsElement.append(card);
  }
}

async function pollTask(jobId) {
  while (true) {
    const response = await fetch(`/api/tasks/${encodeURIComponent(jobId)}`);
    const task = await response.json();
    if (!response.ok) {
      throw new Error(task.detail ?? "Не удалось получить состояние задачи.");
    }

    const normalizedState = (task.status ?? "pending").toLowerCase();
    jobStatus.textContent = stateLabels[normalizedState] ?? task.status;
    jobIndicator.className = "status-indicator";
    if (terminalStates.has(normalizedState)) {
      jobIndicator.classList.add(normalizedState === "completed" ? "done" : "failed");
    } else {
      jobIndicator.classList.add("active");
    }

    if (task.error) {
      jobError.textContent = task.error;
      jobError.hidden = false;
    }
    if (task.results) renderResults(task.results);
    if (terminalStates.has(normalizedState)) return;
    await new Promise((resolve) => window.setTimeout(resolve, 2500));
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  message.textContent = "";
  jobError.hidden = true;
  resultsElement.replaceChildren();

  if (!input.files.length) {
    message.textContent = "Сначала выберите фотографии.";
    return;
  }

  submitButton.disabled = true;
  submitButton.textContent = "Загружаем фотографии…";
  const formData = new FormData();
  for (const file of input.files) formData.append("files", file);

  try {
    const response = await fetch("/api/tasks", { method: "POST", body: formData });
    const task = await response.json();
    if (!response.ok) throw new Error(task.detail ?? "Не удалось создать задачу.");

    jobPanel.hidden = false;
    jobIdElement.textContent = `ID задачи: ${task.job_id}`;
    jobStatus.textContent = "Фотографии загружены, запускаем обработку…";
    jobIndicator.className = "status-indicator active";
    await pollTask(task.job_id);
  } catch (error) {
    message.textContent = error.message || "Произошла ошибка.";
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Загрузить и запустить обработку";
  }
});
