/**
 * Typing Fingerprint Frontend Application
 * Real-time keystroke telemetry, WebSocket streaming, and dynamic visualizer
 */

// Global State
let enrolledProfiles = [];
let activeUser = "";
let liveSocket = null;
let liveEvents = [];
let enrollEvents = [];
let recentRhythmPoints = []; // [{hold: ms, flight: ms}]
let reconnectTimer = null;
let reconnectAttempts = 0;

// Sample sentences for instant onboarding
const SAMPLE_SENTENCES = [
  "The quick brown fox jumps over the lazy dog and types with rhythmic flow.",
  "Keystroke dynamics transform physical typing timing into a biometric identity match.",
  "Consistent motor memory creates unique flight times and key hold durations.",
  "Machine learning models can verify your presence without requiring static passwords.",
  "Every individual produces a distinct cadence across keyboard interactions."
];

// DOM Elements
const selectUser = document.getElementById("selectUser");
const liveInput = document.getElementById("liveInput");
const enrollInput = document.getElementById("enrollInput");
const enrollUsername = document.getElementById("enrollUsername");
const enrollKeystrokeCounter = document.getElementById("enrollKeystrokeCounter");
const confidenceValue = document.getElementById("confidenceValue");
const gaugeFill = document.getElementById("gaugeFill");
const matchBadge = document.getElementById("matchBadge");
const badgeText = document.getElementById("badgeText");
const metricSimilarity = document.getElementById("metricSimilarity");
const metricThreshold = document.getElementById("metricThreshold");
const metricHold = document.getElementById("metricHold");
const metricFlight = document.getElementById("metricFlight");
const liveWpm = document.getElementById("liveWpm");
const diagBufferDepth = document.getElementById("diagBufferDepth");
const rhythmCanvas = document.getElementById("rhythmCanvas");
const statusDot = document.getElementById("statusDot");
const canvasCtx = rhythmCanvas ? rhythmCanvas.getContext("2d") : null;
const explainBox = document.getElementById("explainabilityBox");
const explainReasons = document.getElementById("explainReasons");
const rocCanvas = document.getElementById("rocCanvas");
const rocCtx = rocCanvas ? rocCanvas.getContext("2d") : null;
const connectionToast = document.getElementById("connectionToast");
const toastMsg = document.getElementById("toastMsg");
const samplePromptBar = document.getElementById("samplePromptBar");
const samplePromptText = document.getElementById("samplePromptText");

// Initialize
window.addEventListener("DOMContentLoaded", () => {
  fetchProfiles();
  setupLiveInputListeners();
  setupEnrollInputListeners();
  drawRhythmWaveform();
});

// --- Tab Switching ---
function switchTab(tabId) {
  document.querySelectorAll(".nav-link").forEach(btn => btn.classList.remove("active"));
  document.querySelectorAll(".view").forEach(view => view.classList.remove("active"));

  if (tabId === "live") {
    document.getElementById("tabLiveBtn").classList.add("active");
    document.getElementById("viewLive").classList.add("active");
  } else if (tabId === "sandbox") {
    document.getElementById("tabSandboxBtn").classList.add("active");
    document.getElementById("viewSandbox").classList.add("active");
  } else if (tabId === "benchmark") {
    document.getElementById("tabBenchmarkBtn").classList.add("active");
    document.getElementById("viewBenchmark").classList.add("active");
  } else if (tabId === "enroll") {
    document.getElementById("tabEnrollBtn").classList.add("active");
    document.getElementById("viewEnroll").classList.add("active");
  } else if (tabId === "profiles") {
    document.getElementById("tabProfilesBtn").classList.add("active");
    document.getElementById("viewProfiles").classList.add("active");
    fetchProfiles();
  }
}

// --- Profiles Management ---
async function fetchProfiles() {
  try {
    const res = await fetch("/api/profiles");
    const data = await res.json();
    enrolledProfiles = data.profiles || [];

    document.getElementById("profileCount").textContent = enrolledProfiles.length;

    // Populate Select Dropdown
    selectUser.innerHTML = "";
    if (enrolledProfiles.length === 0) {
      selectUser.innerHTML = '<option value="">-- No profiles enrolled --</option>';
      activeUser = "";
    } else {
      enrolledProfiles.forEach(p => {
        const opt = document.createElement("option");
        opt.value = p.username;
        opt.textContent = `${p.username} (${p.sample_count} strokes)`;
        selectUser.appendChild(opt);
      });
      if (!activeUser || !enrolledProfiles.some(p => p.username === activeUser)) {
        activeUser = enrolledProfiles[0].username;
      }
      selectUser.value = activeUser;
      connectLiveWebSocket(activeUser);
    }

    renderProfilesList();
  } catch (err) {
    console.error("Error fetching profiles:", err);
  }
}

function onUserSelectionChanged() {
  activeUser = selectUser.value;
  if (activeUser) {
    connectLiveWebSocket(activeUser);
  }
  resetLiveSession();
}

function renderProfilesList() {
  const container = document.getElementById("profilesListContainer");
  if (enrolledProfiles.length === 0) {
    container.innerHTML = '<div class="empty-state">No profiles enrolled yet. Click "Enroll Profile" to create one.</div>';
    return;
  }

  container.innerHTML = "";
  enrolledProfiles.forEach(p => {
    const div = document.createElement("div");
    div.className = "profile-item";
    div.innerHTML = `
      <div class="profile-info">
        <h4>${p.username}</h4>
        <p>Samples: ${p.sample_count} | Hold: ${p.baseline_stats.mean_hold.toFixed(1)}ms | Flight: ${p.baseline_stats.mean_flight.toFixed(1)}ms</p>
      </div>
      <div>
        <button class="btn btn-secondary btn-sm" onclick="deleteProfile('${p.username}')">Delete</button>
      </div>
    `;
    container.appendChild(div);
  });
}

async function deleteProfile(username) {
  if (!confirm(`Delete profile '${username}'?`)) return;
  try {
    await fetch(`/api/profiles/${username}`, { method: "DELETE" });
    fetchProfiles();
  } catch (err) {
    console.error("Failed to delete profile:", err);
  }
}

// --- Sample Prompt Helpers ---
function loadSamplePrompt() {
  const randomSentence = SAMPLE_SENTENCES[Math.floor(Math.random() * SAMPLE_SENTENCES.length)];
  if (samplePromptText && samplePromptBar) {
    samplePromptText.textContent = randomSentence;
    samplePromptBar.style.display = "flex";
  }
  if (liveInput) {
    liveInput.value = "";
    liveInput.placeholder = `Type the text above: "${randomSentence.slice(0, 35)}..."`;
    liveInput.focus();
  }
}

function hideSamplePrompt() {
  if (samplePromptBar) samplePromptBar.style.display = "none";
  if (liveInput) {
    liveInput.placeholder = "Type here to test identity matching...";
  }
}

// --- WebSocket Live Connection with Auto-Reconnect ---
function showToast(msg) {
  if (connectionToast && toastMsg) {
    toastMsg.textContent = msg;
    connectionToast.style.display = "flex";
  }
}

function hideToast() {
  if (connectionToast) {
    connectionToast.style.display = "none";
  }
}

function connectLiveWebSocket(username) {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }

  if (liveSocket) {
    liveSocket.onclose = null;
    liveSocket.onerror = null;
    liveSocket.close();
  }

  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/verify/${encodeURIComponent(username)}`;

  try {
    liveSocket = new WebSocket(wsUrl);
  } catch (e) {
    console.error("WS init error:", e);
    scheduleReconnect(username);
    return;
  }

  liveSocket.onopen = () => {
    reconnectAttempts = 0;
    hideToast();
    console.log("WebSocket connected for user:", username);
  };

  liveSocket.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "verification_update") {
        updateBiometricUI(msg.result);
      }
    } catch (e) {
      console.error("Error parsing WS message:", e);
    }
  };

  liveSocket.onclose = () => {
    scheduleReconnect(username);
  };

  liveSocket.onerror = (err) => {
    console.warn("WebSocket error:", err);
  };
}

function scheduleReconnect(username) {
  if (!username) return;
  reconnectAttempts++;
  const delay = Math.min(30000, 1000 * Math.pow(1.5, reconnectAttempts));
  showToast(`Disconnected. Reconnecting in ${Math.round(delay / 1000)}s...`);
  
  if (reconnectTimer) clearTimeout(reconnectTimer);
  reconnectTimer = setTimeout(() => {
    showToast("Reconnecting...");
    connectLiveWebSocket(username);
  }, delay);
}

// --- Real-Time Live Keystroke Capture ---
function setupLiveInputListeners() {
  const keydownTimes = new Map();

  liveInput.addEventListener("keydown", (e) => {
    const now = performance.now();
    const keyId = `${e.code}_${e.key}`;
    if (!keydownTimes.has(keyId)) {
      keydownTimes.set(keyId, now);
      emitKeystrokeEvent({
        type: "keydown",
        key: e.key,
        code: e.code,
        timestamp: now
      });
    }
  });

  liveInput.addEventListener("keyup", (e) => {
    const now = performance.now();
    const keyId = `${e.code}_${e.key}`;
    const downTime = keydownTimes.get(keyId);
    keydownTimes.delete(keyId);

    const ev = {
      type: "keyup",
      key: e.key,
      code: e.code,
      timestamp: now
    };
    emitKeystrokeEvent(ev);

    // Compute live telemetry point for sparkline
    if (downTime) {
      const hold = Math.max(10, now - downTime);
      const prevUp = liveEvents.length > 2 ? liveEvents[liveEvents.length - 2].timestamp : downTime;
      const flight = downTime - prevUp;

      recentRhythmPoints.push({ hold, flight });
      if (recentRhythmPoints.length > 40) recentRhythmPoints.shift();
      drawRhythmWaveform();
    }
  });
}

function emitKeystrokeEvent(ev) {
  liveEvents.push(ev);
  if (liveEvents.length > 150) liveEvents.shift();

  diagBufferDepth.textContent = `${Math.floor(liveEvents.length / 2)} keystrokes`;

  if (liveSocket && liveSocket.readyState === WebSocket.OPEN && activeUser) {
    liveSocket.send(JSON.stringify({
      type: "keystroke",
      event: ev
    }));
  }
}

function resetLiveSession() {
  liveEvents = [];
  recentRhythmPoints = [];
  liveInput.value = "";
  if (diagBufferDepth) diagBufferDepth.textContent = "0 keystrokes";
  liveWpm.textContent = "0 wpm";
  drawRhythmWaveform();

  if (liveSocket && liveSocket.readyState === WebSocket.OPEN) {
    liveSocket.send(JSON.stringify({ type: "reset" }));
  }

  updateBiometricUI({
    match: null,
    confidence: 0,
    similarity: 0.0,
    threshold: 0.75,
    status: "idle",
    features_summary: null
  });
}

// --- Live UI Meter Updates ---
function updateBiometricUI(result) {
  const conf = Math.max(0, Math.min(100, result.confidence || 0));
  confidenceValue.textContent = `${Math.round(conf)}%`;

  if (result.match === true) {
    if (statusDot) statusDot.className = "dot dot-match";
    badgeText.textContent = "Verified";
    badgeText.style.color = "var(--accent-match)";
    confidenceValue.style.color = "var(--accent-match)";
  } else if (result.match === false) {
    if (statusDot) statusDot.className = "dot dot-alert";
    badgeText.textContent = "Mismatch";
    badgeText.style.color = "var(--accent-mismatch)";
    confidenceValue.style.color = "var(--accent-mismatch)";
  } else {
    if (statusDot) statusDot.className = "dot dot-idle";
    badgeText.textContent = "Idle";
    badgeText.style.color = "var(--text-muted)";
    confidenceValue.style.color = "var(--text-main)";
  }

  metricSimilarity.textContent = (result.similarity || 0.0).toFixed(2);
  if (metricThreshold) metricThreshold.textContent = (result.threshold || 0.75).toFixed(2);

  if (result.features_summary) {
    metricHold.textContent = `${Math.round(result.features_summary.avg_hold_ms)}ms`;
    metricFlight.textContent = `${Math.round(result.features_summary.avg_flight_ms)}ms`;
    liveWpm.textContent = `${Math.round(result.features_summary.current_wpm)} wpm`;
  } else {
    metricHold.textContent = "—";
    metricFlight.textContent = "—";
  }

  // Explainability Diagnostics
  if (explainBox && explainReasons) {
    if (result.match === false && result.explainability && result.explainability.anomaly_reasons.length > 0) {
      explainReasons.textContent = result.explainability.anomaly_reasons.join(" • ");
      explainBox.style.display = "flex";
    } else {
      explainBox.style.display = "none";
    }
  }
}

// --- Real-Time Rhythm Waveform Canvas ---
function drawRhythmWaveform() {
  const w = rhythmCanvas.width;
  const h = rhythmCanvas.height;
  canvasCtx.clearRect(0, 0, w, h);

  // Subtle single baseline divider
  canvasCtx.strokeStyle = "#232528";
  canvasCtx.lineWidth = 1;
  canvasCtx.beginPath();
  canvasCtx.moveTo(0, h / 2);
  canvasCtx.lineTo(w, h / 2);
  canvasCtx.stroke();

  if (recentRhythmPoints.length < 2) return;

  const step = w / 40;

  // Draw Flight Times (Lavender line)
  canvasCtx.strokeStyle = "#a78bfa";
  canvasCtx.lineWidth = 1.5;
  canvasCtx.beginPath();
  recentRhythmPoints.forEach((pt, i) => {
    const x = i * step;
    const normFlight = Math.min(1.0, Math.max(0, pt.flight / 350.0));
    const y = h - (normFlight * (h - 16) + 8);
    if (i === 0) canvasCtx.moveTo(x, y);
    else canvasCtx.lineTo(x, y);
  });
  canvasCtx.stroke();

  // Draw Hold Times (Blue line)
  canvasCtx.strokeStyle = "#60a5fa";
  canvasCtx.lineWidth = 1.5;
  canvasCtx.beginPath();
  recentRhythmPoints.forEach((pt, i) => {
    const x = i * step;
    const normHold = Math.min(1.0, Math.max(0, pt.hold / 200.0));
    const y = h - (normHold * (h - 16) + 8);
    if (i === 0) canvasCtx.moveTo(x, y);
    else canvasCtx.lineTo(x, y);
  });
  canvasCtx.stroke();
}

// --- Enrollment Subsystem ---
function setupEnrollInputListeners() {
  enrollInput.addEventListener("keydown", (e) => {
    const now = performance.now();
    enrollEvents.push({
      type: "keydown",
      key: e.key,
      code: e.code,
      timestamp: now
    });
    updateEnrollCounter();
  });

  enrollInput.addEventListener("keyup", (e) => {
    const now = performance.now();
    enrollEvents.push({
      type: "keyup",
      key: e.key,
      code: e.code,
      timestamp: now
    });
    updateEnrollCounter();
  });
}

function updateEnrollCounter() {
  const count = Math.floor(enrollEvents.length / 2);
  enrollKeystrokeCounter.textContent = `${count} / 40 strokes`;
  if (count >= 30) {
    enrollKeystrokeCounter.style.color = "var(--accent-match)";
  } else {
    enrollKeystrokeCounter.style.color = "var(--text-muted)";
  }
}

function resetEnrollSession() {
  enrollEvents = [];
  enrollInput.value = "";
  enrollUsername.value = "";
  updateEnrollCounter();
  const msg = document.getElementById("enrollMessage");
  msg.className = "status-msg";
  msg.style.display = "none";
}

async function submitEnrollment() {
  const username = enrollUsername.value.trim();
  const msg = document.getElementById("enrollMessage");

  if (!username) {
    msg.textContent = "Please provide a username.";
    msg.className = "status-msg error";
    return;
  }

  const count = Math.floor(enrollEvents.length / 2);
  if (count < 20) {
    msg.textContent = `Insufficient keystrokes (${count} recorded). Please type at least 20-30 characters.`;
    msg.className = "status-msg error";
    return;
  }

  const btn = document.getElementById("btnSubmitEnroll");
  btn.disabled = true;
  btn.textContent = "Calibrating Neural Centroid...";

  try {
    const res = await fetch("/api/enroll", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: username,
        events: enrollEvents
      })
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Enrollment failed");
    }

    msg.textContent = `Profile '${username}' enrolled successfully! Dynamic threshold: ${data.data.threshold.toFixed(3)}`;
    msg.className = "status-msg success";

    await fetchProfiles();
    activeUser = username;
    selectUser.value = username;
    connectLiveWebSocket(username);

    setTimeout(() => {
      switchTab("live");
      resetEnrollSession();
    }, 1200);

  } catch (err) {
    msg.textContent = err.message;
    msg.className = "status-msg error";
  } finally {
    btn.disabled = false;
    btn.textContent = "Train & Enroll Profile";
  }
}

// --- Attack Sandbox Simulation ---
async function runAttackSimulation(attackType) {
  if (!activeUser) {
    alert("Please enroll or select an active user profile first.");
    return;
  }

  const resultBox = document.getElementById("attackResultBox");
  const attackName = document.getElementById("attackName");
  const attackMatchBadge = document.getElementById("attackMatchBadge");
  const attackSimilarity = document.getElementById("attackSimilarity");
  const attackConfidence = document.getElementById("attackConfidence");
  const attackStatusText = document.getElementById("attackStatusText");
  const attackExplanation = document.getElementById("attackExplanation");

  resultBox.style.display = "flex";
  attackName.textContent = attackType.replace("_", " ");
  attackStatusText.textContent = "Injecting keystrokes...";

  try {
    const res = await fetch(`/api/simulate-attack/${attackType}`);
    const data = await res.json();

    const verifyRes = await fetch("/api/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: activeUser,
        events: data.events
      })
    });
    const result = await verifyRes.json();

    attackSimilarity.textContent = (result.similarity || 0.0).toFixed(2);
    attackConfidence.textContent = `${Math.round(result.confidence || 0)}%`;

    if (result.match === true) {
      attackMatchBadge.textContent = "Accepted (Bypassed)";
      attackMatchBadge.style.color = "var(--accent-match)";
      attackStatusText.textContent = "Failed to flag impostor";
    } else {
      attackMatchBadge.textContent = "Blocked (Defended)";
      attackMatchBadge.style.color = "var(--accent-mismatch)";
      attackStatusText.textContent = "Successfully rejected attack";
    }

    if (result.explainability && result.explainability.anomaly_reasons.length > 0) {
      attackExplanation.textContent = `Flagged triggers: ${result.explainability.anomaly_reasons.join("; ")}`;
    } else {
      attackExplanation.textContent = `Separated via 64-dim hypersphere cosine boundary (threshold: ${result.threshold}).`;
    }
  } catch (err) {
    console.error("Attack simulation failed:", err);
    attackStatusText.textContent = "Simulation error";
  }
}

// --- Quantitative Benchmark Evaluation ---
async function runBiometricBenchmark() {
  const btn = document.getElementById("btnRunBenchmark");
  const status = document.getElementById("bmStatus");
  const eerVal = document.getElementById("bmEer");
  const aucVal = document.getElementById("bmAuc");
  const genVal = document.getElementById("bmGenuine");
  const impVal = document.getElementById("bmImpostor");

  btn.disabled = true;
  btn.textContent = "Evaluating...";
  status.textContent = "Computing FAR/FRR distributions...";

  try {
    const res = await fetch("/api/benchmark");
    const data = await res.json();

    eerVal.textContent = `${data.eer_percentage}%`;
    aucVal.textContent = data.roc_auc.toFixed(3);
    genVal.textContent = data.genuine_score_mean.toFixed(2);
    impVal.textContent = data.impostor_score_mean.toFixed(2);

    status.textContent = `Evaluated ${data.num_subjects} subjects (${data.genuine_samples_evaluated} genuine vs ${data.impostor_samples_evaluated} impostor tests)`;

    drawRocCurve(data.roc_points);
  } catch (err) {
    console.error("Benchmark failed:", err);
    status.textContent = "Benchmark run error";
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Benchmark";
  }
}

function drawRocCurve(points) {
  if (!rocCanvas || !rocCtx || !points || points.length === 0) return;
  const w = rocCanvas.width;
  const h = rocCanvas.height;
  const pad = 24;

  rocCtx.clearRect(0, 0, w, h);

  // Background grid
  rocCtx.strokeStyle = "#232528";
  rocCtx.lineWidth = 1;
  rocCtx.strokeRect(pad, 10, w - pad * 2, h - pad - 10);

  // Random guessing diagonal (FPR == TPR)
  rocCtx.strokeStyle = "#4b5058";
  rocCtx.setLineDash([4, 4]);
  rocCtx.beginPath();
  rocCtx.moveTo(pad, h - pad);
  rocCtx.lineTo(w - pad, 10);
  rocCtx.stroke();
  rocCtx.setLineDash([]);

  // ROC Curve
  rocCtx.strokeStyle = "#4ade80";
  rocCtx.lineWidth = 2;
  rocCtx.beginPath();

  points.forEach((pt, i) => {
    const x = pad + pt.fpr * (w - pad * 2);
    const y = (h - pad) - pt.tpr * (h - pad - 10);
    if (i === 0) rocCtx.moveTo(x, y);
    else rocCtx.lineTo(x, y);
  });
  rocCtx.stroke();
}

// --- Backup Export & Import ---
async function exportProfilesBackup() {
  try {
    const res = await fetch("/api/profiles/export");
    const data = await res.json();
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `typing_fingerprint_profiles_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    console.error("Export failed:", err);
    alert("Failed to export profiles.");
  }
}

async function importProfilesBackup(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = async (e) => {
    try {
      const json = JSON.parse(e.target.result);
      if (!json.profiles || !Array.isArray(json.profiles)) {
        throw new Error("Invalid backup format: missing 'profiles' list");
      }

      const res = await fetch("/api/profiles/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(json)
      });
      const result = await res.json();
      if (!res.ok) {
        throw new Error(result.detail || "Import failed");
      }

      alert(`Successfully imported ${result.count} profile(s).`);
      await fetchProfiles();
    } catch (err) {
      console.error("Import error:", err);
      alert(`Import error: ${err.message}`);
    } finally {
      event.target.value = "";
    }
  };
  reader.readAsText(file);
}
