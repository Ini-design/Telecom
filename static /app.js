const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const queryInput = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");
const stopBtn = document.getElementById("stop-btn");
const sessionInput = document.getElementById("session-input");
const newSessionBtn = document.getElementById("new-session-btn");
const togglePanelBtn = document.getElementById("toggle-panel-btn");
const clearInsightsBtn = document.getElementById("clear-insights-btn");
const workspaceEl = document.querySelector(".workspace");
const evaluationCard = document.getElementById("evaluation-card");
const analyticsList = document.getElementById("analytics-list");
const analyticsCount = document.getElementById("analytics-count");
const healthPill = document.getElementById("health-pill");
const healthText = document.getElementById("health-text");

let activeController = null;

// Restore saved session ID if present
const savedSession = localStorage.getItem("telecom_session_id");
if (savedSession) {
  sessionInput.value = savedSession;
}
sessionInput.addEventListener("change", () => {
  const val = sessionInput.value.trim() || "default";
  sessionInput.value = val;
  localStorage.setItem("telecom_session_id", val);
});

newSessionBtn.addEventListener("click", () => {
  const freshId = `session-${Date.now().toString(36)}`;
  sessionInput.value = freshId;
  localStorage.setItem("telecom_session_id", freshId);
  appendMessage("assistant", `Started new session: **${freshId}**`);
});

togglePanelBtn.addEventListener("click", () => {
  workspaceEl.classList.toggle("panel-hidden");
});

clearInsightsBtn.addEventListener("click", () => {
  evaluationCard.className = "card empty-state";
  evaluationCard.textContent = "Cleared. Send a message to inspect evaluation.";
  analyticsList.innerHTML = `<div class="card empty-state">Cleared.</div>`;
  analyticsCount.textContent = "0";
});

// Auto-resize textarea & submit on Enter
queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = `${Math.min(queryInput.scrollHeight, 150)}px`;
});

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

stopBtn.addEventListener("click", () => {
  if (activeController) {
    activeController.abort();
  }
});

async function checkHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("Unhealthy");
    const data = await res.json();
    healthPill.classList.remove("offline");
    healthText.textContent = data.ram_safe ? `Online (${data.ram_safe})` : "Online";
  } catch {
    healthPill.classList.add("offline");
    healthText.textContent = "Offline";
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function appendMessage(role, initialText = "") {
  const msgDiv = document.createElement("div");
  msgDiv.className = `message ${role === "user" ? "user-msg" : "assistant-msg"}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const rawDiv = document.createElement("div");
  rawDiv.className = "stream-raw";
  rawDiv.textContent = initialText;
  bubble.appendChild(rawDiv);

  const structuredDiv = document.createElement("div");
  structuredDiv.className = "structured-answer hidden";
  bubble.appendChild(structuredDiv);

  msgDiv.appendChild(bubble);
  messagesEl.appendChild(msgDiv);
  messagesEl.scrollTop = messagesEl.scrollHeight;

  return { msgDiv, bubble, rawDiv, structuredDiv };
}

function renderStructuredAnswer(targetEl, answerObj) {
  if (!answerObj || typeof answerObj !== "object") return;

  const steps = Array.isArray(answerObj.recommended_steps) ? answerObj.recommended_steps : [];
  const evidence = Array.isArray(answerObj.evidence_used) ? answerObj.evidence_used : [];
  const humanEsc = Boolean(answerObj.requires_human_agent);

  targetEl.innerHTML = `
    <div class="meta-badges">
      ${answerObj.problem_category ? `<span class="badge">Category: ${escapeHtml(answerObj.problem_category)}</span>` : ""}
      ${answerObj.confidence_score !== undefined ? `<span class="badge">Confidence: ${escapeHtml(answerObj.confidence_score)}</span>` : ""}
      <span class="badge ${humanEsc ? "warn" : ""}">${humanEsc ? "Human Escalation Recommended" : "Self-Service / Guided"}</span>
    </div>
    ${answerObj.diagnosis ? `<p><strong>Diagnosis:</strong> ${escapeHtml(answerObj.diagnosis)}</p>` : ""}
    ${
      steps.length
        ? `<div><strong>Recommended Steps:</strong><ul class="steps-list">${steps.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul></div>`
        : ""
    }
    ${
      evidence.length
        ? `<div class="meta-badges">${evidence.map((doc) => `<span class="badge">${escapeHtml(doc)}</span>`).join("")}</div>`
        : ""
    }
  `;
  targetEl.classList.remove("hidden");
}

function renderEvaluation(evaluation) {
  if (!evaluation || typeof evaluation !== "object") return;

  evaluationCard.className = "card";
  evaluationCard.innerHTML = `
    <div class="eval-grid">
      <div class="metric-box">
        <span class="metric-label">Score</span>
        <span class="metric-val">${escapeHtml(evaluation.score ?? "N/A")}</span>
      </div>
      <div class="metric-box">
        <span class="metric-label">Grounded</span>
        <span class="metric-val">${escapeHtml(String(evaluation.grounded ?? "N/A"))}</span>
      </div>
      <div class="metric-box">
        <span class="metric-label">Hallucination Risk</span>
        <span class="metric-val">${escapeHtml(evaluation.hallucination_risk ?? "N/A")}</span>
      </div>
      <div class="metric-box">
        <span class="metric-label">Needs Improvement</span>
        <span class="metric-val">${escapeHtml(String(evaluation.needs_improvement ?? "N/A"))}</span>
      </div>
    </div>
    ${evaluation.reason ? `<p><strong>Reason:</strong> ${escapeHtml(evaluation.reason)}</p>` : ""}
  `;
}

function renderAnalytics(analytics) {
  const items = Array.isArray(analytics) ? analytics : [];
  analyticsCount.textContent = String(items.length);

  if (!items.length) {
    analyticsList.innerHTML = `<div class="card empty-state">No analytics recorded yet.</div>`;
    return;
  }

  analyticsList.innerHTML = items
    .slice()
    .reverse()
    .map(
      (item) => `
      <div class="analytics-item">
        <div class="analytics-query">${escapeHtml(item.query || "Query")}</div>
        <div class="analytics-meta">
          <span>Category: <strong>${escapeHtml(item.category || "unknown")}</strong></span>
          <span>•</span>
          <span>Score: <strong>${escapeHtml(item.score ?? "-")}</strong></span>
          <span>•</span>
          <span>Hallucination: <strong>${escapeHtml(item.hallucination ?? "-")}</strong></span>
        </div>
      </div>
    `
    )
    .join("");
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = queryInput.value.trim();
  if (!text || activeController) return;

  const session = (sessionInput.value || "default").trim();
  queryInput.value = "";
  queryInput.style.height = "auto";

  appendMessage("user", text);
  const assistantUi = appendMessage("assistant", "");

  activeController = new AbortController();
  sendBtn.disabled = true;
  stopBtn.classList.remove("hidden");

  let receivedStructuredFinal = false;

  try {
    const res = await fetch("/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session, query: text }),
      signal: activeController.signal,
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `Request failed (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.trim()) continue;
        const packet = JSON.parse(line);

        if (packet.type === "chunk") {
          assistantUi.rawDiv.textContent += packet.text || "";
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (packet.type === "final") {
          receivedStructuredFinal = true;
          // Clear raw text if final structured answer is provided so user sees clean cards
          if (packet.answer && typeof packet.answer === "object") {
            assistantUi.rawDiv.textContent = "";
            renderStructuredAnswer(assistantUi.structuredDiv, packet.answer);
          }
          renderEvaluation(packet.evaluation);
          renderAnalytics(packet.analytics);
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (packet.type === "error") {
          assistantUi.rawDiv.textContent += `\n[Error: ${packet.error}]`;
        }
      }
    }

    if (!receivedStructuredFinal && !assistantUi.rawDiv.textContent.trim()) {
      assistantUi.rawDiv.textContent = "(No response text returned)";
    }
  } catch (err) {
    if (err.name === "AbortError") {
      assistantUi.rawDiv.textContent += "\n[Stream stopped]";
    } else {
      assistantUi.rawDiv.textContent = `Error: ${err.message}`;
    }
  } finally {
    activeController = null;
    sendBtn.disabled = false;
    stopBtn.classList.add("hidden");
  }
});

checkHealth();
setInterval(checkHealth, 30000);
