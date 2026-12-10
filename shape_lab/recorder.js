/**
 * Explicit Start / Stop 16 kHz mono WAV voice recorder for Streamlit Components v2.
 * Shows live timer + real-time microphone level meter and automatically releases the mic on Stop.
 */
export default function ({ parentElement, setStateValue }) {
  const startBtn = parentElement.querySelector("[data-action='start']");
  const stopBtn = parentElement.querySelector("[data-action='stop']");
  const statusEl = parentElement.querySelector("[data-role='status']");
  const meterFill = parentElement.querySelector("[data-role='meter']");
  const listeners = new AbortController();
  const { signal } = listeners;

  let stream = null;
  let audioCtx = null;
  let source = null;
  let processor = null;
  let chunks = [];
  let sampleRate = 48000;
  let recording = false;
  let startedAt = 0;
  let timerId = null;

  function setUi(isRec, msg) {
    startBtn.disabled = isRec;
    stopBtn.disabled = !isRec;
    statusEl.textContent = msg;
    statusEl.classList.toggle("live", isRec);
    if (!isRec) meterFill.style.width = "0%";
  }

  function cleanupAudio() {
    if (timerId) { clearInterval(timerId); timerId = null; }
    if (processor) { try { processor.disconnect(); } catch {} processor = null; }
    if (source) { try { source.disconnect(); } catch {} source = null; }
    if (audioCtx) { try { audioCtx.close(); } catch {} audioCtx = null; }
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    recording = false;
  }

  function downsampleTo16k(buffers, inputRate) {
    let total = 0;
    for (const b of buffers) total += b.length;
    const merged = new Float32Array(total);
    let offset = 0;
    for (const b of buffers) { merged.set(b, offset); offset += b.length; }
    if (inputRate === 16000) return merged;
    const ratio = inputRate / 16000;
    const outLen = Math.max(1, Math.round(merged.length / ratio));
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(merged.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let sum = 0;
      for (let j = start; j < end; j++) sum += merged[j];
      out[i] = sum / (end - start);
    }
    return out;
  }

  function encodeWavBase64(samples, rate) {
    const numSamples = samples.length;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);
    const writeStr = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, numSamples * 2, true);
    let pos = 44;
    for (let i = 0; i < numSamples; i++, pos += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      binary += String.fromCharCode(...bytes.subarray(i, i + step));
    }
    return "data:audio/wav;base64," + btoa(binary);
  }

  function stopAndSend() {
    if (!recording) return;
    const captured = chunks;
    const rate = sampleRate;
    const elapsed = (Date.now() - startedAt) / 1000;
    cleanupAudio();
    if (!captured.length || elapsed < 0.25) {
      setUi(false, "Too short — click Start, speak clearly, then click Stop.");
      return;
    }
    const pcm16k = downsampleTo16k(captured, rate);
    const wav = encodeWavBase64(pcm16k, 16000);
    setUi(false, `Captured ${elapsed.toFixed(1)}s — transcribing…`);
    setStateValue("clip", { wav, seq: Date.now() });
  }

  startBtn.addEventListener("click", async () => {
    if (recording) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setUi(false, "Microphone API unavailable in this browser. Use the fallback uploader below.");
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctx();
      sampleRate = audioCtx.sampleRate || 48000;
      source = audioCtx.createMediaStreamSource(stream);
      processor = audioCtx.createScriptProcessor(4096, 1, 1);
      chunks = [];
      recording = true;
      startedAt = Date.now();

      processor.onaudioprocess = (ev) => {
        if (!recording) return;
        const input = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(input));
        let sumSq = 0;
        for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
        const rms = Math.sqrt(sumSq / input.length);
        const pct = Math.min(100, Math.round(rms * 420));
        meterFill.style.width = pct + "%";
      };
      source.connect(processor);
      processor.connect(audioCtx.destination);
      setUi(true, "● Recording 0.0s — speak your command, then click Stop");
      timerId = setInterval(() => {
        const sec = (Date.now() - startedAt) / 1000;
        statusEl.textContent = `● Recording ${sec.toFixed(1)}s — click Stop when finished`;
        if (sec >= 14.0) stopAndSend();
      }, 100);
    } catch (err) {
      cleanupAudio();
      setUi(false, "Microphone permission denied or unavailable. Check browser permissions.");
    }
  }, { signal });

  stopBtn.addEventListener("click", stopAndSend, { signal });

  return () => {
    cleanupAudio();
    listeners.abort();
  };
}
