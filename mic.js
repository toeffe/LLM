// Hands-free input: sanoASR (English) with a simple energy gate for turn taking.
const local = (p) => new URL(p, import.meta.url).href;
const pending = new Map();
const RPC_MS = 20000;
const LOAD_MS = 60000;
let worker, seq = 0, ready = false, session = null, onWorkerStatus = () => {};

function resetEar(error) {
  ready = false;
  if (worker) {
    worker.terminate();
    worker = null;
  }
  for (const item of pending.values()) item.reject(error || new Error("sanoASR worker stopped"));
  pending.clear();
}

function rpc(type, data = {}, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = ++seq;
    const timer = setTimeout(() => {
      pending.delete(id);
      resetEar(new Error("sanoASR timed out"));
      reject(new Error("sanoASR timed out"));
    }, type === "load" ? LOAD_MS : RPC_MS);
    pending.set(id, {
      resolve: (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      reject: (err) => {
        clearTimeout(timer);
        reject(err);
      },
    });
    worker.postMessage({ id, type, ...data }, transfer);
  });
}

function cleanTranscript(raw) {
  let text = String(raw || "").trim();
  if (!text) return "";
  const letters = text.replace(/[^A-Za-z]/g, "");
  if (letters && letters === letters.toUpperCase()) {
    text = text.toLowerCase().replace(/\bi\b/g, "I");
  }
  if (/^[a-z]/.test(text)) text = text.charAt(0).toUpperCase() + text.slice(1);
  if (!/[.!?…]$/u.test(text)) text += ".";
  return text;
}

function hushWords(raw) {
  return String(raw || "")
    .toLowerCase()
    .replace(/[^a-z\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function isHushCommand(raw) {
  const words = hushWords(raw);
  if (!words) return false;
  return /^(please |ok |okay )?(shush+|shh+|hush|quiet|silence|stop talking|stop speaking|stop it|be quiet|shut up|enough|that s enough|thats enough)( please)?$/.test(words);
}

async function loadEar(onState) {
  if (ready) return;
  if (!worker) {
    worker = new Worker(local("./vendor/sanoasr/worker.js"), { type: "module" });
    worker.onmessage = ({ data }) => {
      if (data?.event === "status" && data.message) {
        onWorkerStatus(data.message);
        return;
      }
      const item = pending.get(data.id);
      if (!item) return;
      pending.delete(data.id);
      data.error ? item.reject(new Error(data.error)) : item.resolve(data.result);
    };
    worker.onerror = (event) => {
      resetEar(new Error(event.message || "sanoASR worker failed"));
    };
  }
  onWorkerStatus = onState || (() => {});
  const manifestURL = local("./vendor/sanoasr/models.json");
  const { models } = await (await fetch(manifestURL)).json();
  const model = models.find((entry) => entry.id === "sanoasr-5m");
  if (!model) throw new Error("sanoASR-5M is missing from models.json");
  await rpc("load", { model, manifestURL });
  ready = true;
}

export const micOn = () => Boolean(session);

const ALIAS_IDS = new Set(["default", "communications"]);
const LIVE_FLOOR = 0.0008;

function stopStream(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

async function measureMic(deviceId) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: false,
      autoGainControl: false,
      deviceId: { exact: deviceId },
    },
  });
  const context = new AudioContext();
  try {
    await context.resume();
    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();
    analyser.fftSize = 2048;
    source.connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    const started = performance.now();
    let peak = 0;
    while (performance.now() - started < 350) {
      analyser.getFloatTimeDomainData(samples);
      let sum = 0;
      for (const sample of samples) sum += sample * sample;
      peak = Math.max(peak, Math.sqrt(sum / samples.length));
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
    return peak;
  } finally {
    stopStream(stream);
    await context.close();
  }
}

export async function chooseActiveMic(preferredId) {
  if (preferredId && !ALIAS_IDS.has(preferredId)) return preferredId;
  const warm = await navigator.mediaDevices.getUserMedia({ audio: true });
  stopStream(warm);
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter(
    (device) => device.kind === "audioinput" && device.deviceId && !ALIAS_IDS.has(device.deviceId)
  );
  if (devices.length <= 1) return devices[0]?.deviceId || preferredId || "";
  let bestId = "";
  let bestLevel = 0;
  for (const device of devices) {
    try {
      const level = await measureMic(device.deviceId);
      if (level > bestLevel) {
        bestLevel = level;
        bestId = device.deviceId;
      }
    } catch { /* Skip a busy or blocked input */ }
  }
  return bestLevel >= LIVE_FLOOR ? bestId : preferredId || "";
}

export function activeMicId(track, devices = []) {
  const settings = track?.getSettings?.() || {};
  if (settings.deviceId && !ALIAS_IDS.has(settings.deviceId)) return settings.deviceId;
  const label = track?.label || "";
  const match = devices.find((device) => device.label && label && (device.label === label || label.includes(device.label) || device.label.includes(label)));
  return match?.deviceId || settings.deviceId || "";
}

export async function stopMic() {
  const current = session;
  session = null;
  if (!current) return;
  current.stream.getTracks().forEach((track) => track.stop());
  current.node?.port.postMessage("stop");
  await current.context.close();
}

export async function startMic({ deviceId, isBusy, isSpeaking, onText, onHush, onLevel, onState }) {
  if (session) await stopMic();
  const context = new AudioContext();
  let stream;
  try {
    await context.resume();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        ...(deviceId && { deviceId: { exact: deviceId } }),
      },
    });
    onState("Loading sanoASR…");
    await loadEar(onState);
    await context.audioWorklet.addModule(local("./vendor/sanoasr/capture-worklet.js"));
    const node = new AudioWorkletNode(context, "sanoasr-capture", { outputChannelCount: [1] });
    const mute = context.createGain();
    mute.gain.value = 0;
    const current = (session = { context, stream, node, mute });
    let noise = 0.003, heard = [], before = [], quiet = 0, working = false;
    node.port.onmessage = async ({ data }) => {
      const pcm = data.pcm;
      if (!pcm || session !== current) return;
      const level = Math.sqrt(pcm.reduce((sum, sample) => sum + sample * sample, 0) / pcm.length);
      onLevel(level);
      const speaking = Boolean(isSpeaking?.());
      // While a reply is running, keep listening so a hush can stop generation and speech.
      if (working || (isBusy() && !speaking)) {
        heard = [];
        before = [];
        return;
      }
      const loud = level > Math.max(0.004, noise * 2.5);
      if (!heard.length) {
        if (!loud) {
          noise = 0.9 * noise + 0.1 * level;
          before = [...before, pcm].slice(-2);
          return;
        }
        heard = [...before, pcm];
        quiet = 0;
        onState("Hearing you…");
        return;
      }
      heard.push(pcm);
      quiet = loud ? 0 : quiet + 1;
      if (quiet < 3 && heard.length < 90) return;
      const chunks = heard;
      heard = [];
      before = [];
      working = true;
      try {
        onState("Transcribing…");
        await rpc("begin");
        for (const chunk of chunks) await rpc("audio", { pcm: chunk }, [chunk.buffer]);
        const raw = (await rpc("finish")).secondPass;
        const hush = isHushCommand(raw);
        const talking = Boolean(isSpeaking?.());
        if (session === current) onState(talking && !hush ? "Speaking…" : "Listening");
        if (hush && session === current) onHush?.();
        else if (!talking) {
          const text = cleanTranscript(raw);
          if (text && session === current) onText(text);
        }
      } catch (error) {
        const short = /too short/i.test(error.message || "");
        if (session === current) onState(short ? "Listening" : `Could not transcribe: ${error.message}`);
      }
      working = false;
    };
    context.createMediaStreamSource(stream).connect(node);
    node.connect(mute);
    mute.connect(context.destination);
    return stream.getAudioTracks()[0];
  } catch (error) {
    session = null;
    stream?.getTracks().forEach((track) => track.stop());
    await context.close();
    throw error;
  }
}
