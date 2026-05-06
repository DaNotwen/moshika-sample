/**
 * Moshi Test App — Frontend
 *
 * Protocol (binary over WebSocket):
 *   Client → Server:  0x01 + Float32 PCM bytes  (24 kHz, mono)
 *   Server → Client:  0x00 = handshake ready
 *                     0x01 + Float32 PCM bytes  = Moshi audio
 *                     0x02 + UTF-8 text          = Moshi text token
 *                     0x03 + JSON string         = status message
 */

/* ─── Constants ─────────────────────────────────────────────── */
const TARGET_SR   = 24000;   // Moshi sample rate
const FRAME_SIZE  = 1920;    // Moshi's frame size (24000 / 12.5)
const WS_URL      = `ws://${location.host}/ws`;

/* ─── DOM refs ───────────────────────────────────────────────── */
const loadingScreen  = document.getElementById('loading-screen');
const mainArea       = document.getElementById('main-area');
const transcript     = document.getElementById('transcript');
const transcriptInner= document.getElementById('transcript-inner');
const statusDot      = document.getElementById('status-dot');
const statusText     = document.getElementById('status-text');
const loadingText    = document.getElementById('loading-text');
const loadingSub     = document.getElementById('loading-sub');
const loadingBar     = document.getElementById('loading-bar');
const talkBtn        = document.getElementById('talk-btn');
const orbHint        = document.getElementById('orb-hint');
const moshiCanvas    = document.getElementById('moshi-canvas');
const userCanvas     = document.getElementById('user-canvas');
const moshiGlow      = moshiCanvas.parentElement.querySelector('.viz-glow');
const userGlow       = userCanvas.parentElement.querySelector('.viz-glow');

/* ─── State ──────────────────────────────────────────────────── */
let ws           = null;
let audioCtx     = null;
let micStream    = null;
let micSource    = null;
let micProcessor = null;
let isRecording  = false;
let moshiPcmBuf  = [];       // queue of Float32Arrays for playback
let loadProgress = 0;
let loadInterval = null;

/* ─── Background particles ───────────────────────────────────── */
(function spawnParticles() {
  const container = document.getElementById('bg-particles');
  for (let i = 0; i < 60; i++) {
    const el = document.createElement('div');
    el.className = 'particle';
    const size = Math.random() * 2.5 + 0.5;
    el.style.cssText = `
      width: ${size}px; height: ${size}px;
      left: ${Math.random() * 100}%;
      top:  ${Math.random() * 100}%;
      --dur: ${(Math.random() * 5 + 3).toFixed(1)}s;
      --max-opacity: ${(Math.random() * 0.35 + 0.05).toFixed(2)};
      animation-delay: ${(Math.random() * 8).toFixed(1)}s;
    `;
    container.appendChild(el);
  }
})();

/* ─── Canvas visualizers ─────────────────────────────────────── */
function resizeCanvases() {
  [moshiCanvas, userCanvas].forEach(c => {
    c.width  = c.offsetWidth  * devicePixelRatio;
    c.height = c.offsetHeight * devicePixelRatio;
  });
}
resizeCanvases();
window.addEventListener('resize', resizeCanvases);

/**
 * Draw a bar-style equalizer on a canvas from a Float32Array of samples.
 * @param {HTMLCanvasElement} canvas
 * @param {Float32Array} data  - time-domain PCM  OR  frequency-magnitude data
 * @param {'moshi'|'user'} role
 * @param {boolean} isFreq  - if true, treat data as frequency bins
 */
function drawEqualizer(canvas, data, role, isFreq = false) {
  const ctx    = canvas.getContext('2d');
  const W      = canvas.width;
  const H      = canvas.height;
  const bars   = 48;
  const gap    = 3;
  const bw     = (W - gap * (bars + 1)) / bars;

  const colorA = role === 'moshi' ? '#00e5ff' : '#ff6b35';
  const colorB = role === 'moshi' ? '#7c3aed' : '#ff1493';

  ctx.clearRect(0, 0, W, H);

  for (let i = 0; i < bars; i++) {
    const sampleIdx = isFreq
      ? Math.floor(i * data.length / bars)
      : Math.floor(i * data.length / bars);
    const raw    = data[sampleIdx] || 0;
    const norm   = isFreq ? raw / 255 : Math.abs(raw);
    const height = Math.max(4, norm * H * 0.9);
    const x      = gap + i * (bw + gap);
    const y      = (H - height) / 2;

    const grad = ctx.createLinearGradient(x, y, x, y + height);
    grad.addColorStop(0, colorA);
    grad.addColorStop(1, colorB);
    ctx.fillStyle = grad;

    // Rounded bar
    const r = Math.min(bw / 2, 4);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + bw - r, y);
    ctx.quadraticCurveTo(x + bw, y, x + bw, y + r);
    ctx.lineTo(x + bw, y + height - r);
    ctx.quadraticCurveTo(x + bw, y + height, x + bw - r, y + height);
    ctx.lineTo(x + r, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
    ctx.fill();
  }
}

/** Draw an idle "flatline" animation */
function drawIdle(canvas, role) {
  const ctx = canvas.getContext('2d');
  const W   = canvas.width;
  const H   = canvas.height;
  const bars = 48;
  const gap  = 3;
  const bw   = (W - gap * (bars + 1)) / bars;
  const color = role === 'moshi' ? 'rgba(0,229,255,0.2)' : 'rgba(255,107,53,0.2)';
  const t = performance.now() / 1000;

  ctx.clearRect(0, 0, W, H);
  for (let i = 0; i < bars; i++) {
    const wave = (Math.sin(t * 1.5 + i * 0.3) * 0.5 + 0.5) * 0.08 + 0.02;
    const height = Math.max(4, wave * H);
    const x = gap + i * (bw + gap);
    const y = (H - height) / 2;
    ctx.fillStyle = color;
    ctx.fillRect(x, y, bw, height);
  }
}

let idleAnimId = null;
function startIdleAnimation() {
  const loop = () => {
    drawIdle(moshiCanvas, 'moshi');
    drawIdle(userCanvas, 'user');
    idleAnimId = requestAnimationFrame(loop);
  };
  loop();
}
function stopIdleAnimation() {
  if (idleAnimId) { cancelAnimationFrame(idleAnimId); idleAnimId = null; }
}

/* ─── Loading progress simulation ───────────────────────────── */
const loadingMessages = [
  'Fetching weights from HuggingFace…',
  'Loading Mimi neural codec…',
  'Initializing Moshi LM (7B params)…',
  'Warming up GPU inference…',
  'Almost ready…',
];
let loadMsgIdx = 0;

function startLoadingAnimation() {
  loadProgress = 0;
  loadInterval = setInterval(() => {
    if (loadProgress < 90) {
      loadProgress += Math.random() * 4 + 1;
      loadingBar.style.width = Math.min(loadProgress, 90) + '%';
    }
    loadMsgIdx = (loadMsgIdx + 1) % loadingMessages.length;
    loadingSub.textContent = loadingMessages[loadMsgIdx];
  }, 2500);
}

function finishLoadingAnimation() {
  clearInterval(loadInterval);
  loadingBar.style.width = '100%';
  setTimeout(() => {
    loadingScreen.classList.add('hidden');
    mainArea.classList.remove('hidden');
    transcript.classList.remove('hidden');
    // Canvases were inside display:none — offsetWidth was 0 until now.
    // Use rAF so the browser completes layout before we read dimensions.
    requestAnimationFrame(() => {
      resizeCanvases();
      startIdleAnimation();
    });
  }, 600);
}

/* ─── Status helpers ─────────────────────────────────────────── */
function setStatus(state, text) {
  statusDot.className = 'status-dot ' + state;
  statusText.textContent = text;
}

/* ─── Audio utils ────────────────────────────────────────────── */
function createAudioCtx() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: TARGET_SR,
    });
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
}

/** Resample a Float32Array from srcSR to TARGET_SR using linear interpolation */
function resample(input, srcSR) {
  if (srcSR === TARGET_SR) return input;
  const ratio  = srcSR / TARGET_SR;
  const outLen = Math.round(input.length / ratio);
  const out    = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const src = i * ratio;
    const lo  = Math.floor(src);
    const hi  = Math.min(lo + 1, input.length - 1);
    const frac= src - lo;
    out[i] = input[lo] * (1 - frac) + input[hi] * frac;
  }
  return out;
}

/* ─── AnalyserNode for user mic ──────────────────────────────── */
let userAnalyser   = null;
let moshiAnalyser  = null;
let userFreqData   = null;
let moshiFreqData  = null;
let vizAnimId      = null;

function startVizLoop() {
  stopIdleAnimation();
  const loop = () => {
    // Re-check canvas dimensions in case they were resized
    if (userCanvas.width === 0) resizeCanvases();

    if (userAnalyser && userFreqData) {
      userAnalyser.getByteFrequencyData(userFreqData);
      drawEqualizer(userCanvas, userFreqData, 'user', true);
      const hasSignal = userFreqData.some(v => v > 10);
      userGlow.classList.toggle('active', hasSignal);
    } else {
      drawIdle(userCanvas, 'user');
    }
    if (moshiAnalyser && moshiFreqData) {
      moshiAnalyser.getByteFrequencyData(moshiFreqData);
      drawEqualizer(moshiCanvas, moshiFreqData, 'moshi', true);
      const hasSignal = moshiFreqData.some(v => v > 10);
      moshiGlow.classList.toggle('active', hasSignal);
    } else {
      drawIdle(moshiCanvas, 'moshi');
    }
    vizAnimId = requestAnimationFrame(loop);
  };
  loop();
}

function stopVizLoop() {
  if (vizAnimId) { cancelAnimationFrame(vizAnimId); vizAnimId = null; }
  moshiGlow.classList.remove('active');
  userGlow.classList.remove('active');
  startIdleAnimation();
}

/* ─── Moshi audio playback with jitter buffer ───────────────── */
// On Jetson the GPU runs slower than real-time: frames arrive in bursts.
// We accumulate JITTER_MS of audio before starting playback so there is
// always enough ahead of the speaker cursor and gaps/clicks don't occur.
const JITTER_MS      = 350;   // ms to buffer before first playback
const STALE_THRESH   = 0.15;  // s — if we fall this far behind, reset

let pcmQueue         = [];    // pending Float32Arrays not yet scheduled
let pcmQueueSamples  = 0;     // total samples in pcmQueue
let schedulerRunning = false;
let nextPlayTime     = 0;

function _ensureMoshiAnalyser() {
  if (!moshiAnalyser) {
    moshiAnalyser = audioCtx.createAnalyser();
    moshiAnalyser.fftSize = 2048;   // 1024 bins → rich frequency detail
    moshiFreqData = new Uint8Array(moshiAnalyser.frequencyBinCount);
    moshiAnalyser.connect(audioCtx.destination);
  }
}

function _schedulePcmChunk(samples) {
  const buf = audioCtx.createBuffer(1, samples.length, TARGET_SR);
  buf.copyToChannel(samples, 0);
  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(moshiAnalyser);
  src.start(nextPlayTime);
  nextPlayTime += buf.duration;
}

function _flushQueue() {
  const now = audioCtx.currentTime;
  // Starvation: playhead has fallen behind real-time — reset
  if (nextPlayTime < now - STALE_THRESH) {
    schedulerRunning = false;
    pcmQueue = [];
    pcmQueueSamples = 0;
    return;
  }
  while (pcmQueue.length) {
    const samples = pcmQueue.shift();
    pcmQueueSamples -= samples.length;
    _schedulePcmChunk(samples);
  }
}

function enqueueMoshiAudio(float32Samples) {
  if (!audioCtx) return;
  _ensureMoshiAnalyser();

  pcmQueue.push(float32Samples);
  pcmQueueSamples += float32Samples.length;

  if (!schedulerRunning) {
    // Don't start until we have enough buffered to survive GPU burst delays
    const jitterSamples = (JITTER_MS / 1000) * TARGET_SR;
    if (pcmQueueSamples < jitterSamples) return;
    schedulerRunning = true;
    nextPlayTime = audioCtx.currentTime + 0.04; // small initial safety margin
  }

  _flushQueue();
}

/* ─── WebSocket setup ────────────────────────────────────────── */
function connect() {
  setStatus('loading', 'Connecting…');
  startLoadingAnimation();
  ws = new WebSocket(WS_URL);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    setStatus('loading', 'Loading model…');
    loadingText.textContent = 'Loading Moshi AI Model';
  };

  ws.onmessage = (evt) => {
    const data = evt.data;
    if (!(data instanceof ArrayBuffer)) return;
    const view = new Uint8Array(data);
    const kind = view[0];

    if (kind === 0x00) {
      // Handshake — model is ready
      finishLoadingAnimation();
      setStatus('ready', 'Ready');
      orbHint.textContent = 'Click to start talking';
      talkBtn.disabled = false;
    }

    else if (kind === 0x01) {
      // Moshi audio PCM — slice(1) creates a new aligned ArrayBuffer (offset must be
      // a multiple of 4 for Float32Array; byte offset 1 is invalid).
      const pcm = new Float32Array(data.slice(1));
      enqueueMoshiAudio(pcm);
      setStatus('moshi-speaking', 'Moshi speaking…');
    }

    else if (kind === 0x02) {
      // Text token
      const text = new TextDecoder().decode(new Uint8Array(data, 1));
      appendToken(text);
    }

    else if (kind === 0x03) {
      const json = new TextDecoder().decode(new Uint8Array(data, 1));
      try {
        const msg = JSON.parse(json);
        if (msg.type === 'loading') {
          loadingSub.textContent = msg.message;
        } else if (msg.type === 'error') {
          setStatus('error', 'Error');
          loadingText.textContent = 'Error loading model';
          loadingSub.textContent = msg.message;
          clearInterval(loadInterval);
        } else if (msg.type === 'ready') {
          // will be confirmed by 0x00 handshake
        }
      } catch (_) {}
    }
  };

  ws.onclose = () => {
    setStatus('error', 'Disconnected');
    stopVizLoop();
    stopRecording();
    talkBtn.disabled = true;
    orbHint.textContent = 'Connection lost — refresh to reconnect';
  };

  ws.onerror = () => {
    setStatus('error', 'WebSocket error');
  };
}

/* ─── Microphone streaming ───────────────────────────────────── */
async function startRecording() {
  createAudioCtx();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { sampleRate: { ideal: TARGET_SR }, channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    alert('Microphone access denied: ' + err.message);
    return;
  }

  isRecording = true;

  // Build pipeline: mic → analyser → scriptProcessor → WS
  micSource = audioCtx.createMediaStreamSource(micStream);

  userAnalyser = audioCtx.createAnalyser();
  userAnalyser.fftSize = 2048;  // 1024 bins → rich frequency detail
  userFreqData = new Uint8Array(userAnalyser.frequencyBinCount);
  micSource.connect(userAnalyser);

  // ScriptProcessor for capturing PCM to send to the server.
  // Must be connected to destination to trigger onaudioprocess, but we
  // route through a gain=0 node so nothing is audible (no mic echo).
  const bufSize = 4096;
  micProcessor = audioCtx.createScriptProcessor(bufSize, 1, 1);
  userAnalyser.connect(micProcessor);
  const silentGain = audioCtx.createGain();
  silentGain.gain.value = 0;
  micProcessor.connect(silentGain);
  silentGain.connect(audioCtx.destination);

  let pending = new Float32Array(0);

  micProcessor.onaudioprocess = (e) => {
    if (!isRecording || !ws || ws.readyState !== WebSocket.OPEN) return;

    const raw = e.inputBuffer.getChannelData(0);
    const srcSR = audioCtx.sampleRate;
    const pcm = resample(raw, srcSR);

    // Concatenate with pending buffer
    const combined = new Float32Array(pending.length + pcm.length);
    combined.set(pending);
    combined.set(pcm, pending.length);
    pending = combined;

    // Send in FRAME_SIZE chunks
    while (pending.length >= FRAME_SIZE) {
      const chunk = pending.slice(0, FRAME_SIZE);
      pending = pending.slice(FRAME_SIZE);
      const msg = new Uint8Array(1 + chunk.byteLength);
      msg[0] = 0x01;
      msg.set(new Uint8Array(chunk.buffer), 1);
      ws.send(msg);
    }
  };

  startVizLoop();
  setStatus('talking', 'You are talking…');
  orbHint.textContent = 'Click to stop';
  talkBtn.classList.add('recording');
}

function stopRecording() {
  isRecording = false;
  if (micProcessor) { micProcessor.disconnect(); micProcessor = null; }
  if (userAnalyser) { userAnalyser.disconnect(); userAnalyser = null; userFreqData = null; }
  if (micSource)    { micSource.disconnect(); micSource = null; }
  if (micStream)    { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
  talkBtn.classList.remove('recording');
  orbHint.textContent = 'Click to start talking';
  setStatus('ready', 'Ready');

  // Keep moshi visualizer running but user goes idle
  if (moshiAnalyser) {
    // keep viz loop for Moshi
  } else {
    stopVizLoop();
  }
}

/* ─── Transcript ─────────────────────────────────────────────── */
function appendToken(text) {
  const span = document.createElement('span');
  span.className = 'text-token';
  span.textContent = text;
  transcriptInner.appendChild(span);
  transcript.scrollTop = transcript.scrollHeight;
}

/* ─── Button handler ─────────────────────────────────────────── */
talkBtn.disabled = true;
talkBtn.addEventListener('click', async () => {
  if (!audioCtx) createAudioCtx();
  if (isRecording) {
    stopRecording();
  } else {
    await startRecording();
  }
});

/* ─── Start ──────────────────────────────────────────────────── */
connect();
