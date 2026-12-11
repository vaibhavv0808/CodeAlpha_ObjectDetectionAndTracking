/**
 * Real-Time Browser Object Detection & SORT-Style Multi-Object Tracking
 * Uses TensorFlow.js COCO-SSD + IoU/Constant-Velocity Bipartite Tracker
 *
 * Author: Vaibhav Verma
 * Project: CodeAlpha_ObjectDetectionAndTracking (CodeAlpha AI Internship - Task 4)
 */

(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // Geometry & Optimal Assignment Helpers
  // ---------------------------------------------------------------------------

  function computeIoU(boxA, boxB) {
    const x1 = Math.max(boxA[0], boxB[0]);
    const y1 = Math.max(boxA[1], boxB[1]);
    const x2 = Math.min(boxA[2], boxB[2]);
    const y2 = Math.min(boxA[3], boxB[3]);

    const interW = Math.max(0, x2 - x1);
    const interH = Math.max(0, y2 - y1);
    const interArea = interW * interH;
    if (interArea <= 0) return 0;

    const areaA = Math.max(0, boxA[2] - boxA[0]) * Math.max(0, boxA[3] - boxA[1]);
    const areaB = Math.max(0, boxB[2] - boxB[0]) * Math.max(0, boxB[3] - boxB[1]);
    const union = areaA + areaB - interArea;
    return union > 0 ? interArea / union : 0;
  }

  /**
   * Solve minimum-cost bipartite matching (Hungarian / Munkres algorithm) on
   * an N x M cost matrix padded to a square matrix of size K = max(N, M).
   * Returns an array of [rowIndex, colIndex] pairs for original indices.
   */
  function hungarianAssignment(costMatrix) {
    const nRows = costMatrix.length;
    const nCols = nRows > 0 ? costMatrix[0].length : 0;
    if (nRows === 0 || nCols === 0) return [];

    const size = Math.max(nRows, nCols);
    const a = Array.from({ length: size + 1 }, () => new Float64Array(size + 1));
    for (let i = 0; i < nRows; i++) {
      for (let j = 0; j < nCols; j++) {
        a[i + 1][j + 1] = costMatrix[i][j];
      }
    }

    const u = new Float64Array(size + 1);
    const v = new Float64Array(size + 1);
    const p = new Int32Array(size + 1);
    const way = new Int32Array(size + 1);

    for (let i = 1; i <= size; i++) {
      p[0] = i;
      let j0 = 0;
      const minv = new Float64Array(size + 1).fill(Infinity);
      const used = new Uint8Array(size + 1);

      do {
        used[j0] = 1;
        const i0 = p[j0];
        let delta = Infinity;
        let j1 = 0;

        for (let j = 1; j <= size; j++) {
          if (used[j]) continue;
          const cur = a[i0][j] - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }

        for (let j = 0; j <= size; j++) {
          if (used[j]) {
            u[p[j]] += delta;
            v[j] -= delta;
          } else {
            minv[j] -= delta;
          }
        }

        j0 = j1;
      } while (p[j0] !== 0);

      do {
        const j1 = way[j0];
        p[j0] = p[j1];
        j0 = j1;
      } while (j0 !== 0);
    }

    const pairs = [];
    for (let j = 1; j <= size; j++) {
      if (p[j] > 0 && p[j] <= nRows && j <= nCols) {
        pairs.push([p[j] - 1, j - 1]);
      }
    }
    return pairs;
  }

  function trackColor(trackId) {
    const hue = (trackId * 53) % 360;
    return `hsl(${hue}, 88%, 62%)`;
  }

  // ---------------------------------------------------------------------------
  // Real-Time IoU + Constant-Velocity SORT-Style Tracker
  // ---------------------------------------------------------------------------

  class TrackState {
    constructor(bbox, id, label, score) {
      this.id = id;
      this.label = label;
      this.score = score;

      const w = Math.max(1, bbox[2] - bbox[0]);
      const h = Math.max(1, bbox[3] - bbox[1]);
      this.cx = bbox[0] + w * 0.5;
      this.cy = bbox[1] + h * 0.5;
      this.w = w;
      this.h = h;

      this.vx = 0;
      this.vy = 0;
      this.vw = 0;
      this.vh = 0;

      this.hits = 1;
      this.hitStreak = 1;
      this.timeSinceUpdate = 0;
    }

    predict() {
      // Constant-velocity motion model with gentle damping when coasting
      const damping = this.timeSinceUpdate > 0 ? 0.85 : 1.0;
      this.vx *= damping;
      this.vy *= damping;
      this.vw *= 0.8;
      this.vh *= 0.8;

      this.cx += this.vx;
      this.cy += this.vy;
      this.w = Math.max(4, this.w + this.vw);
      this.h = Math.max(4, this.h + this.vh);

      if (this.timeSinceUpdate > 0) {
        this.hitStreak = 0;
      }
      this.timeSinceUpdate += 1;

      return this.getBox();
    }

    update(bbox, label, score) {
      const w = Math.max(1, bbox[2] - bbox[0]);
      const h = Math.max(1, bbox[3] - bbox[1]);
      const newCx = bbox[0] + w * 0.5;
      const newCy = bbox[1] + h * 0.5;

      // Exponentially smoothed velocity update (Kalman-style gain)
      const alpha = 0.65;
      const beta = 0.35;
      this.vx = (1 - beta) * this.vx + beta * (newCx - this.cx);
      this.vy = (1 - beta) * this.vy + beta * (newCy - this.cy);
      this.vw = (1 - beta) * this.vw + beta * (w - this.w);
      this.vh = (1 - beta) * this.vh + beta * (h - this.h);

      this.cx = (1 - alpha) * this.cx + alpha * newCx;
      this.cy = (1 - alpha) * this.cy + alpha * newCy;
      this.w = (1 - alpha) * this.w + alpha * w;
      this.h = (1 - alpha) * this.h + alpha * h;

      this.label = label;
      this.score = score;
      this.hits += 1;
      this.hitStreak += 1;
      this.timeSinceUpdate = 0;
    }

    getBox() {
      return [
        this.cx - this.w * 0.5,
        this.cy - this.h * 0.5,
        this.cx + this.w * 0.5,
        this.cy + this.h * 0.5,
      ];
    }
  }

  class SortTracker {
    constructor({ maxAge = 12, minHits = 2, iouThreshold = 0.3 } = {}) {
      this.maxAge = maxAge;
      this.minHits = minHits;
      this.iouThreshold = iouThreshold;
      this.tracks = [];
      this.frameCount = 0;
      this.nextId = 1;
      this.seenIds = new Set();
    }

    reset() {
      this.tracks = [];
      this.frameCount = 0;
      this.nextId = 1;
      this.seenIds.clear();
    }

    update(detections) {
      this.frameCount += 1;
      const predictedBoxes = this.tracks.map((t) => t.predict());

      const nDet = detections.length;
      const nTrk = predictedBoxes.length;
      const matchedDet = new Set();
      const matchedTrk = new Set();

      if (nDet > 0 && nTrk > 0) {
        const costMatrix = Array.from({ length: nDet }, (_, d) =>
          Array.from({ length: nTrk }, (_, t) => {
            const iou = computeIoU(detections[d].bbox, predictedBoxes[t]);
            return 1 - iou;
          })
        );

        const pairs = hungarianAssignment(costMatrix);
        for (const [dIdx, tIdx] of pairs) {
          const iou = 1 - costMatrix[dIdx][tIdx];
          if (iou >= this.iouThreshold) {
            const det = detections[dIdx];
            this.tracks[tIdx].update(det.bbox, det.class, det.score);
            matchedDet.add(dIdx);
            matchedTrk.add(tIdx);
          }
        }
      }

      // Spawn new tracks for unmatched detections
      for (let d = 0; d < nDet; d++) {
        if (!matchedDet.has(d)) {
          const det = detections[d];
          this.tracks.push(
            new TrackState(det.bbox, this.nextId++, det.class, det.score)
          );
        }
      }

      // Filter surviving and confirmed active tracks
      const activeTracks = [];
      const surviving = [];

      for (const trk of this.tracks) {
        if (trk.timeSinceUpdate <= this.maxAge) {
          surviving.push(trk);
        }
        if (
          trk.timeSinceUpdate === 0 &&
          (trk.hitStreak >= this.minHits || this.frameCount <= this.minHits)
        ) {
          this.seenIds.add(trk.id);
          activeTracks.push({
            id: trk.id,
            label: trk.label,
            score: trk.score,
            bbox: trk.getBox(),
            color: trackColor(trk.id),
          });
        }
      }

      this.tracks = surviving;
      return activeTracks;
    }
  }

  // ---------------------------------------------------------------------------
  // DOM References & Application State
  // ---------------------------------------------------------------------------

  const dom = {
    modelStatusBadge: document.getElementById("modelStatusBadge"),
    modelStatusText: document.getElementById("modelStatusText"),
    fpsValue: document.getElementById("fpsValue"),
    cameraModeBtn: document.getElementById("cameraModeBtn"),
    videoModeBtn: document.getElementById("videoModeBtn"),
    cameraControls: document.getElementById("cameraControls"),
    videoControls: document.getElementById("videoControls"),
    toggleCameraBtn: document.getElementById("toggleCameraBtn"),
    switchCameraBtn: document.getElementById("switchCameraBtn"),
    videoFileInput: document.getElementById("videoFileInput"),
    playPauseVideoBtn: document.getElementById("playPauseVideoBtn"),
    snapshotBtn: document.getElementById("snapshotBtn"),
    confSlider: document.getElementById("confSlider"),
    confValue: document.getElementById("confValue"),
    activeModeLabel: document.getElementById("activeModeLabel"),
    cameraFacingLabel: document.getElementById("cameraFacingLabel"),
    stageFrame: document.getElementById("stageFrame"),
    video: document.getElementById("videoElement"),
    canvas: document.getElementById("overlayCanvas"),
    emptyState: document.getElementById("emptyState"),
    emptyTitle: document.getElementById("emptyTitle"),
    emptyDesc: document.getElementById("emptyDesc"),
    statusMessage: document.getElementById("statusMessage"),
    activeCount: document.getElementById("activeCount"),
    uniqueCount: document.getElementById("uniqueCount"),
    trackedList: document.getElementById("trackedList"),
    resetTrackerBtn: document.getElementById("resetTrackerBtn"),
  };

  const ctx = dom.canvas.getContext("2d");
  const tracker = new SortTracker({ maxAge: 12, minHits: 2, iouThreshold: 0.3 });

  const state = {
    model: null,
    mode: "camera", // 'camera' | 'video'
    facingMode: "environment", // 'environment' | 'user'
    cameraStream: null,
    videoObjectUrl: null,
    hasLoadedVideo: false,
    isRunning: false,
    isDetecting: false,
    rafId: null,
    confThreshold: 0.4,
    emaFps: 0,
    lastFrameTime: 0,
    lastTracks: [],
  };

  // ---------------------------------------------------------------------------
  // UI Helpers
  // ---------------------------------------------------------------------------

  function setStatusMessage(text, isError = false) {
    dom.statusMessage.textContent = text;
    dom.statusMessage.classList.toggle("is-error", isError);
  }

  function setModelStatus(kind, text) {
    dom.modelStatusBadge.classList.remove("status-loading", "status-ready", "status-error");
    dom.modelStatusBadge.classList.add(`status-${kind}`);
    dom.modelStatusText.textContent = text;
  }

  function syncCanvasDimensions() {
    const vw = dom.video.videoWidth;
    const vh = dom.video.videoHeight;
    if (!vw || !vh) return;

    if (dom.canvas.width !== vw || dom.canvas.height !== vh) {
      dom.canvas.width = vw;
      dom.canvas.height = vh;
      dom.stageFrame.style.aspectRatio = `${vw} / ${vh}`;
    }
  }

  function clearOverlay() {
    ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
    dom.fpsValue.textContent = "0.0";
    dom.activeCount.textContent = "0";
    dom.trackedList.innerHTML =
      '<p class="list-placeholder">No active tracks yet. Start a camera or video to begin.</p>';
  }

  function renderTelemetry(tracks) {
    dom.activeCount.textContent = String(tracks.length);
    dom.uniqueCount.textContent = String(tracker.seenIds.size);

    if (tracks.length === 0) {
      dom.trackedList.innerHTML =
        '<p class="list-placeholder">Scanning frames... waiting for objects above confidence threshold.</p>';
      return;
    }

    const fragment = document.createDocumentFragment();
    const sorted = [...tracks].sort((a, b) => a.id - b.id);

    for (const trk of sorted) {
      const item = document.createElement("div");
      item.className = "track-item";

      const left = document.createElement("div");
      left.className = "track-left";

      const swatch = document.createElement("span");
      swatch.className = "track-swatch";
      swatch.style.backgroundColor = trk.color;

      const meta = document.createElement("div");
      meta.className = "track-meta";

      const title = document.createElement("span");
      title.className = "track-title";
      title.textContent = trk.label;

      const idSpan = document.createElement("span");
      idSpan.className = "track-id";
      idSpan.textContent = `ID: ${trk.id}`;

      meta.appendChild(title);
      meta.appendChild(idSpan);
      left.appendChild(swatch);
      left.appendChild(meta);

      const conf = document.createElement("span");
      conf.className = "track-conf";
      conf.textContent = `${Math.round(trk.score * 100)}%`;

      item.appendChild(left);
      item.appendChild(conf);
      fragment.appendChild(item);
    }

    dom.trackedList.innerHTML = "";
    dom.trackedList.appendChild(fragment);
  }

  function drawOverlay(tracks, fps) {
    syncCanvasDimensions();
    const w = dom.canvas.width;
    const h = dom.canvas.height;
    if (!w || !h) return;

    ctx.clearRect(0, 0, w, h);

    // Scale line & font sizes gracefully with video resolution
    const scale = Math.max(0.85, Math.min(1.8, w / 720));
    const fontSize = Math.round(14 * scale);
    const lineWidth = Math.max(2, Math.round(2.5 * scale));

    ctx.font = `600 ${fontSize}px "Inter", system-ui, sans-serif`;
    ctx.textBaseline = "top";

    for (const trk of tracks) {
      const x1 = Math.max(0, trk.bbox[0]);
      const y1 = Math.max(0, trk.bbox[1]);
      const x2 = Math.min(w, trk.bbox[2]);
      const y2 = Math.min(h, trk.bbox[3]);
      const bw = Math.max(2, x2 - x1);
      const bh = Math.max(2, y2 - y1);

      // Bounding box
      ctx.strokeStyle = trk.color;
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(x1, y1, bw, bh);

      // Subtle translucent fill
      ctx.fillStyle = trk.color.replace("hsl(", "hsla(").replace(")", ", 0.12)");
      ctx.fillRect(x1, y1, bw, bh);

      // Label pill
      const caption = `ID: ${trk.id} | ${trk.label} ${Math.round(trk.score * 100)}%`;
      const padX = Math.round(7 * scale);
      const padY = Math.round(4 * scale);
      const textWidth = ctx.measureText(caption).width;
      const pillW = Math.min(w - x1, textWidth + padX * 2);
      const pillH = fontSize + padY * 2;
      const pillY = y1 - pillH >= 0 ? y1 - pillH : y1;

      ctx.fillStyle = trk.color;
      ctx.fillRect(x1, pillY, pillW, pillH);

      ctx.fillStyle = "#081018";
      ctx.fillText(caption, x1 + padX, pillY + padY);
    }

    // Live FPS & Active Count HUD on canvas
    const hudText = `FPS: ${fps.toFixed(1)}  |  Active: ${tracks.length}  |  Unique: ${tracker.seenIds.size}`;
    const hudFont = Math.round(13 * scale);
    ctx.font = `600 ${hudFont}px "JetBrains Mono", monospace`;
    const hudW = ctx.measureText(hudText).width + 22 * scale;
    const hudH = hudFont + 16 * scale;

    ctx.fillStyle = "rgba(11, 15, 23, 0.78)";
    ctx.fillRect(12, 12, hudW, hudH);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    ctx.lineWidth = 1;
    ctx.strokeRect(12, 12, hudW, hudH);

    ctx.fillStyle = "#f1f5f9";
    ctx.fillText(hudText, 12 + 11 * scale, 12 + 8 * scale);
  }

  // ---------------------------------------------------------------------------
  // Detection + Tracking Loop
  // ---------------------------------------------------------------------------

  function stopLoop() {
    state.isRunning = false;
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  async function processFrame(now) {
    if (!state.isRunning) return;

    if (
      state.model &&
      !state.isDetecting &&
      dom.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
      !dom.video.paused &&
      !dom.video.ended
    ) {
      state.isDetecting = true;
      try {
        const predictions = await state.model.detect(dom.video, 30, state.confThreshold);
        const detections = predictions.map((pred) => {
          const [x, y, width, height] = pred.bbox;
          return {
            bbox: [x, y, x + width, y + height],
            class: pred.class,
            score: pred.score,
          };
        });

        const tracks = tracker.update(detections);
        state.lastTracks = tracks;

        if (state.lastFrameTime > 0) {
          const instFps = 1000 / Math.max(1, now - state.lastFrameTime);
          state.emaFps =
            state.emaFps === 0 ? instFps : state.emaFps * 0.8 + instFps * 0.2;
        }
        state.lastFrameTime = now;
        dom.fpsValue.textContent = state.emaFps.toFixed(1);

        drawOverlay(tracks, state.emaFps);
        renderTelemetry(tracks);
      } catch (err) {
        console.error("Inference error:", err);
      } finally {
        state.isDetecting = false;
      }
    }

    if (state.isRunning) {
      state.rafId = requestAnimationFrame(processFrame);
    }
  }

  function startLoop() {
    if (state.isRunning) return;
    state.isRunning = true;
    state.lastFrameTime = 0;
    state.emaFps = 0;
    state.rafId = requestAnimationFrame(processFrame);
  }

  // ---------------------------------------------------------------------------
  // Camera & Video Controls
  // ---------------------------------------------------------------------------

  function stopCamera() {
    stopLoop();
    if (state.cameraStream) {
      for (const track of state.cameraStream.getTracks()) {
        track.stop();
      }
      state.cameraStream = null;
    }
    dom.video.srcObject = null;
    dom.toggleCameraBtn.textContent = "Start Camera";
    dom.toggleCameraBtn.classList.remove("is-active");
    dom.switchCameraBtn.disabled = true;
    dom.snapshotBtn.disabled = true;
    if (state.mode === "camera") {
      dom.emptyState.classList.remove("hidden");
    }
    clearOverlay();
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatusMessage("Camera API is unavailable in this browser context (HTTPS required).", true);
      return;
    }

    stopCamera();
    tracker.reset();
    dom.uniqueCount.textContent = "0";
    setStatusMessage("Requesting camera permission...");

    try {
      const constraints = {
        audio: false,
        video: {
          facingMode: { ideal: state.facingMode },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      state.cameraStream = stream;
      dom.video.srcObject = stream;
      dom.video.loop = false;
      await dom.video.play();

      syncCanvasDimensions();
      dom.emptyState.classList.add("hidden");
      dom.toggleCameraBtn.textContent = "Stop Camera";
      dom.toggleCameraBtn.classList.add("is-active");
      dom.switchCameraBtn.disabled = false;
      dom.snapshotBtn.disabled = false;
      dom.cameraFacingLabel.textContent =
        state.facingMode === "user" ? "Front" : "Rear / Default";

      setStatusMessage("Live camera tracking active.");
      startLoop();
    } catch (err) {
      console.error("Camera error:", err);
      setStatusMessage(`Camera access failed: ${err.message}`, true);
      stopCamera();
    }
  }

  function clearUploadedVideo() {
    stopLoop();
    dom.video.pause();
    dom.video.removeAttribute("src");
    dom.video.load();
    if (state.videoObjectUrl) {
      URL.revokeObjectURL(state.videoObjectUrl);
      state.videoObjectUrl = null;
    }
    state.hasLoadedVideo = false;
    dom.playPauseVideoBtn.disabled = true;
    dom.playPauseVideoBtn.textContent = "Play";
    dom.snapshotBtn.disabled = true;
    clearOverlay();
  }

  function switchMode(nextMode) {
    if (state.mode === nextMode) return;
    state.mode = nextMode;

    const isCam = nextMode === "camera";
    dom.cameraModeBtn.classList.toggle("active", isCam);
    dom.cameraModeBtn.setAttribute("aria-selected", String(isCam));
    dom.videoModeBtn.classList.toggle("active", !isCam);
    dom.videoModeBtn.setAttribute("aria-selected", String(!isCam));

    dom.cameraControls.classList.toggle("hidden", !isCam);
    dom.videoControls.classList.toggle("hidden", isCam);
    dom.activeModeLabel.textContent = isCam ? "Live Camera" : "Upload Video";

    tracker.reset();
    dom.uniqueCount.textContent = "0";
    setStatusMessage("");

    if (isCam) {
      clearUploadedVideo();
      dom.emptyTitle.textContent = "Ready for Live Camera";
      dom.emptyDesc.innerHTML =
        'Click <strong>Start Camera</strong> to begin real-time detection and tracking.';
      dom.emptyState.classList.remove("hidden");
    } else {
      stopCamera();
      dom.emptyTitle.textContent = "Upload a Video File";
      dom.emptyDesc.innerHTML =
        'Choose an MP4 or WebM video file to run frame-by-frame object detection and SORT tracking.';
      dom.emptyState.classList.remove("hidden");
    }
  }

  // ---------------------------------------------------------------------------
  // Event Listeners
  // ---------------------------------------------------------------------------

  dom.cameraModeBtn.addEventListener("click", () => switchMode("camera"));
  dom.videoModeBtn.addEventListener("click", () => switchMode("video"));

  dom.toggleCameraBtn.addEventListener("click", () => {
    if (state.cameraStream) {
      stopCamera();
      setStatusMessage("Camera stopped.");
    } else {
      startCamera();
    }
  });

  dom.switchCameraBtn.addEventListener("click", () => {
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    if (state.cameraStream) {
      startCamera();
    } else {
      dom.cameraFacingLabel.textContent =
        state.facingMode === "user" ? "Front" : "Rear / Default";
    }
  });

  dom.videoFileInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    stopCamera();
    clearUploadedVideo();
    tracker.reset();
    dom.uniqueCount.textContent = "0";

    state.videoObjectUrl = URL.createObjectURL(file);
    dom.video.src = state.videoObjectUrl;
    dom.video.loop = true;
    state.hasLoadedVideo = true;

    dom.video.onloadedmetadata = () => {
      syncCanvasDimensions();
      dom.emptyState.classList.add("hidden");
      dom.playPauseVideoBtn.disabled = false;
      dom.snapshotBtn.disabled = false;
      dom.playPauseVideoBtn.textContent = "Pause";
      setStatusMessage(`Tracking video: ${file.name}`);

      dom.video
        .play()
        .then(() => startLoop())
        .catch((err) => {
          dom.playPauseVideoBtn.textContent = "Play";
          setStatusMessage(`Click Play to start video (${err.message}).`);
        });
    };

    dom.video.onerror = () => {
      setStatusMessage("Could not decode the selected video file.", true);
      clearUploadedVideo();
      dom.emptyState.classList.remove("hidden");
    };
  });

  dom.playPauseVideoBtn.addEventListener("click", () => {
    if (!state.hasLoadedVideo) return;
    if (dom.video.paused || dom.video.ended) {
      dom.video.play().then(() => {
        dom.playPauseVideoBtn.textContent = "Pause";
        startLoop();
      });
    } else {
      dom.video.pause();
      dom.playPauseVideoBtn.textContent = "Play";
      stopLoop();
    }
  });

  dom.confSlider.addEventListener("input", (event) => {
    const pct = Number(event.target.value);
    state.confThreshold = pct / 100;
    dom.confValue.textContent = `${pct}%`;
  });

  dom.resetTrackerBtn.addEventListener("click", () => {
    tracker.reset();
    state.lastTracks = [];
    dom.uniqueCount.textContent = "0";
    dom.activeCount.textContent = "0";
    if (!state.isRunning) {
      clearOverlay();
    } else {
      renderTelemetry([]);
    }
    setStatusMessage("Tracker IDs reset.");
  });

  dom.snapshotBtn.addEventListener("click", () => {
    if (!dom.video.videoWidth || !dom.video.videoHeight) return;

    const exportCanvas = document.createElement("canvas");
    exportCanvas.width = dom.video.videoWidth;
    exportCanvas.height = dom.video.videoHeight;
    const exportCtx = exportCanvas.getContext("2d");

    exportCtx.drawImage(dom.video, 0, 0, exportCanvas.width, exportCanvas.height);
    exportCtx.drawImage(dom.canvas, 0, 0, exportCanvas.width, exportCanvas.height);

    const link = document.createElement("a");
    link.download = `tracking-snapshot-${Date.now()}.png`;
    link.href = exportCanvas.toDataURL("image/png");
    link.click();
    setStatusMessage("Annotated snapshot downloaded.");
  });

  // ---------------------------------------------------------------------------
  // Model Initialization
  // ---------------------------------------------------------------------------

  async function initModel() {
    setModelStatus("loading", "Loading COCO-SSD...");
    setStatusMessage("Downloading TensorFlow.js COCO-SSD weights in browser...");
    try {
      await tf.ready();
      state.model = await cocoSsd.load({ base: "lite_mobilenet_v2" });
      setModelStatus("ready", "Model Ready (COCO-SSD)");
      dom.toggleCameraBtn.disabled = false;
      setStatusMessage("AI model ready. Start your camera or upload a video.");
    } catch (err) {
      console.error("Model load failed:", err);
      setModelStatus("error", "Model Load Failed");
      setStatusMessage(
        "Failed to load TensorFlow.js COCO-SSD model. Check your internet connection and reload.",
        true
      );
    }
  }

  initModel();
})();
