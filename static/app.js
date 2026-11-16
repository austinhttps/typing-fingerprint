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
const canvasCtx = rhythmCanvas.getContext("2d");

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

// --- WebSocket Live Connection ---
function connectLiveWebSocket(username) {
  if (liveSocket) {
    liveSocket.close();
  }

  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/verify/${encodeURIComponent(username)}`;

  liveSocket = new WebSocket(wsUrl);

  liveSocket.onopen = () => {
    console.log("WebSocket connected for user:", username);
  };

  liveSocket.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "verification_update") {
      updateBiometricUI(msg.result);
    }
  };

  liveSocket.onerror = (err) => {
    console.error("WebSocket error:", err);
  };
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
