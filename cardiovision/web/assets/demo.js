import { plotWaveform } from "./waveform.js";
import { translate } from "./language.js";

const run = document.querySelector("#run");
const status = document.querySelector("#prediction-status");
const version = document.querySelector("#model-version");
const canvas = document.querySelector("#waveform");
const lead = document.querySelector("#lead");
const signalMessage = document.querySelector("#signal-message");
const scores = [...document.querySelectorAll(".score")];
const labels = scores.map((row) => row.querySelector("strong").textContent);
let recording;
let recordingFailed = false;
let feedback = [];
let prediction;
let contextRevision = 0;
if (document.documentElement.dataset.portal === "yes") {
  const channel = new BroadcastChannel("tdm-context");
  channel.addEventListener("message", () => {
    contextRevision++;
    clearPrediction();
    showStatus("", "");
  });
}

function showStatus(vi, en) {
  feedback = [vi, en];
  status.textContent = translate(vi, en);
}

function drawWaveform() {
  if (!recording) {
    signalMessage.textContent = recordingFailed ?
      translate("Không tải được ECG mẫu. Tải lại trang để thử lại.", "Public recording could not be loaded. Reload to try again.") :
      translate("Đang tải ECG mẫu…", "Loading public recording…");
    return;
  }
  const samples = recording.samples[recording.lead_order.indexOf(lead.value)];
  const peak = plotWaveform(canvas, samples);
  if (!peak) return;
  canvas.setAttribute("aria-label", translate(`Dạng sóng ECG mẫu, chuyển đạo ${lead.value}, 10 giây`,
    `Public ECG waveform, lead ${lead.value}, 10 seconds`));
  signalMessage.textContent = translate(`Chuyển đạo ${lead.value} · thang đo ±${peak.toFixed(2)} mV`,
    `Lead ${lead.value} · ±${peak.toFixed(2)} mV plot scale`);
}

async function loadRecording() {
  try {
    const response = await fetch("/demo/sample.json");
    if (!response.ok) throw new Error("Sample unavailable");
    recording = await response.json();
    lead.disabled = false;
  } catch {
    recordingFailed = true;
  }
  drawWaveform();
}

function paintPrediction() {
  version.hidden = !prediction;
  version.textContent = prediction?.model_version ?? "";
  scores.forEach((row, index) => {
    const code = labels[index];
    const selected = prediction?.predicted_labels.includes(code);
    row.classList.toggle("selected", Boolean(selected));
    row.querySelector("output").textContent = prediction ? prediction.scores[code].toFixed(4) : "—";
    const decision = row.querySelector("[data-cutoff]");
    const outcome = selected ? translate("Đạt ngưỡng", "Threshold met") : translate("Dưới ngưỡng", "Below threshold");
    decision.textContent = prediction ? `${decision.dataset.cutoff} · ${outcome}` : decision.dataset.cutoff;
  });
}

function clearPrediction() {
  prediction = undefined;
  paintPrediction();
}

document.querySelector("#hero-run").addEventListener("click", () => run.click());

run.addEventListener("click", async () => {
  const revision = contextRevision;
  run.disabled = true;
  clearPrediction();
  showStatus("Đang chạy dự đoán…", "Running inference…");
  let path = "/demo/prediction";
  try {
    let headers = {};
    if (document.documentElement.dataset.portal === "yes") {
      const session = await fetch("/portal/session", {cache: "no-store", signal: AbortSignal.timeout(5000)});
      if (session.ok) {
        const state = await session.json();
        if (!state.verified || !state.active_organization) {
          location.assign("/workspace?next=test");
          return;
        }
        path = "/portal/predictions/sample";
        headers = {"X-CSRF-Token": state.csrf_token, "X-Organization": state.active_organization.id};
      } else if (session.status !== 401) throw new Error("Session check failed");
    }
    const response = await fetch(path, {
      headers, method: "POST", signal: AbortSignal.timeout(10000),
    });
    if (revision !== contextRevision) return;
    if (response.status === 403 && path === "/demo/prediction") {
      location.assign("/workspace?next=test");
      return;
    }
    if (response.status === 429) {
      const wait = Number(response.headers.get("Retry-After"));
      if (wait > 0) showStatus(`Đã đạt giới hạn. Thử lại sau ${wait} giây.`, `Limit reached. Try again in ${wait} seconds.`);
      else showStatus("Đã đạt giới hạn. Vui lòng thử lại sau.", "Limit reached. Try again shortly.");
      return;
    }
    if (!response.ok) throw new Error("Inference failed");
    const result = await response.json();
    if (revision !== contextRevision) return;
    if (!labels.every((label) => Number.isFinite(result.scores?.[label])) ||
        !Array.isArray(result.predicted_labels) || typeof result.model_version !== "string") {
      throw new Error("Invalid demo response");
    }
    prediction = result;
    paintPrediction();
    const selected = result.predicted_labels.join(", ");
    if (selected) showStatus(`Nhãn đạt ngưỡng: ${selected}.`, `Threshold met for ${selected}.`);
    else showStatus("Không có nhãn nào đạt ngưỡng.", "No label reached its threshold.");
  } catch {
    if (revision !== contextRevision) return;
    if (path === "/portal/predictions/sample") {
      showStatus("Dự đoán chưa có kết quả. Kiểm tra Usage trước khi thử lại.", "Prediction unavailable. Check Usage before retrying.");
    } else {
      showStatus("Dự đoán chưa có kết quả. Vui lòng thử lại.", "Prediction unavailable. Try again.");
    }
  } finally {
    run.disabled = false;
  }
});

document.addEventListener("tdm-language-change", () => {
  status.textContent = translate(...feedback) ?? "";
  drawWaveform();
  paintPrediction();
});
lead.addEventListener("change", drawWaveform);
new ResizeObserver(drawWaveform).observe(canvas);
showStatus("Sẵn sàng chạy ECG mẫu.", "Ready to run the public sample.");
loadRecording();
