export interface RecorderSession {
  stop(): Promise<Blob>;
  cancel(): void;
  mimeType: string;
}

export type AudioPlaybackStatus = "playing" | "paused" | "completed" | "failed";

export interface AudioPlaybackEvents {
  onState(status: AudioPlaybackStatus, error?: string): void;
}

export async function isValidWav(blob: Blob): Promise<boolean> {
  const mime = blob.type.split(";", 1)[0].trim().toLowerCase();
  if (!blob.size || !["audio/wav", "audio/x-wav", "audio/wave"].includes(mime)) return false;
  const bytes = new Uint8Array(await blob.arrayBuffer());
  if (bytes.length < 44) return false;
  const ascii = (start: number, length: number) => String.fromCharCode(...bytes.subarray(start, start + length));
  if (ascii(0, 4) !== "RIFF" || ascii(8, 4) !== "WAVE") return false;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const declaredSize = view.getUint32(4, true);
  if (declaredSize < 36 || declaredSize + 8 > bytes.length) return false;

  let position = 12;
  let hasFormat = false;
  let hasAudio = false;
  while (position + 8 <= bytes.length) {
    const chunkName = ascii(position, 4);
    const chunkSize = view.getUint32(position + 4, true);
    const chunkStart = position + 8;
    const chunkEnd = chunkStart + chunkSize;
    if (chunkEnd > declaredSize + 8 || chunkEnd > bytes.length) return false;
    if (chunkName === "fmt ") hasFormat = chunkSize >= 16;
    if (chunkName === "data") hasAudio = chunkSize > 0;
    position = chunkEnd + (chunkSize % 2);
  }
  return hasFormat && hasAudio;
}

/** Owns one audio element at a time and revokes its object URL on every exit path. */
export class WavAudioPlayback {
  private audio: HTMLAudioElement | null = null;
  private objectUrl: string | null = null;
  private generation = 0;
  private finish: (() => void) | null = null;

  async play(blob: Blob, events: AudioPlaybackEvents): Promise<void> {
    this.stop();
    const generation = this.generation;
    if (!(await isValidWav(blob))) {
      throw new Error("The speech service returned invalid WAV audio. Retry, or enable browser speech in Preferences.");
    }
    if (generation !== this.generation) return;

    const url = URL.createObjectURL(blob);
    const player = new Audio(url);
    this.audio = player;
    this.objectUrl = url;

    await new Promise<void>((resolve, reject) => {
      let settled = false;
      const release = () => {
        if (this.audio === player) this.audio = null;
        if (this.objectUrl === url) {
          URL.revokeObjectURL(url);
          this.objectUrl = null;
        }
        this.finish = null;
      };
      const settle = (error?: Error) => {
        if (settled) return;
        settled = true;
        release();
        if (error) reject(error);
        else resolve();
      };
      const current = () => generation === this.generation && this.audio === player;
      this.finish = () => settle();

      player.onplay = () => { if (current()) events.onState("playing"); };
      player.onpause = () => {
        if (current() && !player.ended) events.onState("paused");
      };
      player.onended = () => {
        if (!current()) return;
        events.onState("completed");
        settle();
      };
      player.onerror = () => {
        if (!current()) return;
        const error = new Error("The browser could not decode the speech audio. Try again or enable browser speech in Preferences.");
        events.onState("failed", error.message);
        settle(error);
      };

      void player.play().then(() => {
        if (!current()) {
          player.pause();
          return;
        }
        events.onState("playing");
      }).catch(() => {
        if (!current()) return;
        const error = new Error("The browser blocked audio playback. Press Listen again or enable browser speech in Preferences.");
        events.onState("failed", error.message);
        settle(error);
      });
    });
  }

  pause() {
    this.audio?.pause();
  }

  resume(): Promise<void> {
    return this.audio?.paused ? this.audio.play() : Promise.resolve();
  }

  stop() {
    this.generation += 1;
    const player = this.audio;
    this.audio = null;
    if (player) {
      player.onplay = null;
      player.onpause = null;
      player.onended = null;
      player.onerror = null;
      player.pause();
      try { player.currentTime = 0; } catch { /* The media may not have loaded metadata yet. */ }
    }
    if (this.objectUrl) URL.revokeObjectURL(this.objectUrl);
    this.objectUrl = null;
    this.finish?.();
    this.finish = null;
  }
}

export function browserVoiceKey(voice: SpeechSynthesisVoice): string {
  return `${voice.name} · ${voice.lang}`;
}

export function browserLanguageForText(text: string): string | null {
  const scripts: Array<[string, RegExp]> = [
    ["ar-SA", /[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]/g],
    ["hi-IN", /[\u0900-\u097f]/g], ["bn-BD", /[\u0980-\u09ff]/g],
    ["pa-IN", /[\u0a00-\u0a7f]/g], ["gu-IN", /[\u0a80-\u0aff]/g],
    ["or-IN", /[\u0b00-\u0b7f]/g], ["ta-IN", /[\u0b80-\u0bff]/g],
    ["te-IN", /[\u0c00-\u0c7f]/g], ["kn-IN", /[\u0c80-\u0cff]/g],
    ["ml-IN", /[\u0d00-\u0d7f]/g], ["ru-RU", /[\u0400-\u052f]/g],
    ["he-IL", /[\u0590-\u05ff]/g], ["ja-JP", /[\u3040-\u30ff]/g],
    ["zh-CN", /[\u3400-\u9fff]/g], ["ko-KR", /[\uac00-\ud7af]/g],
    ["en-US", /[A-Za-z]/g],
  ];
  const counts = scripts.map(([language, pattern]) => [language, text.match(pattern)?.length ?? 0] as const);
  const [language, count] = counts.sort((left, right) => right[1] - left[1])[0] ?? [null, 0];
  return count ? language : "en-US";
}

function waitForVoices(signal?: AbortSignal): Promise<SpeechSynthesisVoice[]> {
  const synthesis = window.speechSynthesis;
  const available = synthesis.getVoices();
  if (available.length || typeof synthesis.addEventListener !== "function") return Promise.resolve(available);
  if (signal?.aborted) return Promise.resolve([]);
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      window.clearTimeout(timer);
      synthesis.removeEventListener("voiceschanged", update);
      signal?.removeEventListener("abort", finish);
      resolve(synthesis.getVoices());
    };
    const update = () => { if (synthesis.getVoices().length) finish(); };
    const timer = window.setTimeout(finish, 1200);
    synthesis.addEventListener("voiceschanged", update);
    signal?.addEventListener("abort", finish, { once: true });
  });
}

export function chooseBrowserVoice(
  voices: SpeechSynthesisVoice[], language: string | null, requestedVoice: string,
): { voice?: SpeechSynthesisVoice; error?: string } {
  if (!language) return { error: "This response’s language could not be identified for browser speech." };
  const baseLanguage = language.split("-")[0].toLowerCase();
  // Browser voice lists can include network services, even as the default.
  const localVoices = voices.filter((voice) => voice.localService);
  const compatible = localVoices.filter((voice) => voice.lang.toLowerCase().split("-")[0] === baseLanguage);
  if (requestedVoice) {
    const selected = localVoices.find((voice) => browserVoiceKey(voice) === requestedVoice)
      ?? compatible.find((voice) => voice.name === requestedVoice);
    if (!selected) return { error: "The selected voice is unavailable on this device. Choose a local voice in Preferences." };
    if (!compatible.includes(selected)) {
      return { error: `The selected browser voice does not support ${language}. Choose a compatible voice in Preferences.` };
    }
    return { voice: selected };
  }
  const voice = compatible.find((item) => item.default) ?? compatible[0];
  return voice
    ? { voice }
    : { error: `No browser voice for ${language} is available. Choose a compatible voice in Preferences.` };
}

export function cleanSpeechTextLocally(text: string): string {
  return text
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/https?:\/\/\S+|www\.\S+/gi, " ")
    .replace(/^\s{0,3}#{1,6}\s+/gm, "")
    .replace(/^\s{0,3}(?:[-*+]\s+|\d+[.)]\s+)/gm, "")
    .replace(/[>*_`~]/g, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

const mimeCandidates = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/mp4",
  "audio/ogg;codecs=opus",
  "audio/ogg",
];

export async function startRecording(signal?: AbortSignal): Promise<RecorderSession> {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    throw new Error("This browser does not support microphone recording.");
  }
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    if (error instanceof DOMException && error.name === "NotAllowedError") {
      throw new Error("Microphone access was denied. Allow microphone access in your browser settings.");
    }
    if (error instanceof DOMException && ["NotFoundError", "DevicesNotFoundError"].includes(error.name)) {
      throw new Error("No microphone was found. Connect a microphone and try again.");
    }
    throw new Error("The microphone could not be started. Check browser permissions and try again.");
  }

  // Permission can be granted after a user has left the chat or kiosk.
  if (signal?.aborted) {
    stream.getTracks().forEach((track) => track.stop());
    throw new DOMException("Recording cancelled", "AbortError");
  }
  const mimeType = typeof MediaRecorder.isTypeSupported === "function"
    ? mimeCandidates.find((type) => MediaRecorder.isTypeSupported(type)) ?? ""
    : "";
  let recorder: MediaRecorder;
  try {
    recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  } catch {
    stream.getTracks().forEach((track) => track.stop());
    throw new Error("This browser does not support a compatible audio format.");
  }
  const chunks: BlobPart[] = [];
  let released = false;
  const releaseTracks = () => {
    if (released) return;
    released = true;
    stream.getTracks().forEach((track) => track.stop());
  };
  recorder.addEventListener("stop", releaseTracks, { once: true });
  recorder.addEventListener("error", releaseTracks, { once: true });
  recorder.addEventListener("dataavailable", (event) => {
    if (event.data.size) chunks.push(event.data);
  });
  try {
    recorder.start();
  } catch {
    releaseTracks();
    throw new Error("Recording could not start. Check your microphone and try again.");
  }

  return {
    mimeType: recorder.mimeType || mimeType || "audio/webm",
    stop: () => new Promise<Blob>((resolve, reject) => {
      if (released || recorder.state === "inactive") {
        releaseTracks();
        reject(new Error("The microphone stopped unexpectedly. Please record again."));
        return;
      }
      recorder.addEventListener("stop", () => {
        const blob = new Blob(chunks, { type: recorder.mimeType || mimeType || "audio/webm" });
        if (!blob.size) reject(new Error("The recording was empty. Speak for a little longer and retry."));
        else resolve(blob);
      }, { once: true });
      recorder.addEventListener("error", () => {
        reject(new Error("Recording failed. Check your microphone and retry."));
      }, { once: true });
      try { recorder.stop(); } catch (error) { releaseTracks(); reject(error); }
    }),
    cancel: () => {
      try { if (recorder.state !== "inactive") recorder.stop(); }
      finally { releaseTracks(); }
    },
  };
}

export async function speakInBrowser(
  text: string,
  voiceName: string,
  rate: number,
  onFinish?: () => void,
  onError?: (message: string) => void,
  signal?: AbortSignal,
): Promise<{ voiceName: string } | { error: string }> {
  if (!("speechSynthesis" in window) || typeof SpeechSynthesisUtterance === "undefined") {
    return { error: "Browser speech is not available in this browser." };
  }
  const language = browserLanguageForText(text);
  const voices = await waitForVoices(signal);
  if (signal?.aborted) return { error: "Speech playback was stopped." };
  const selected = chooseBrowserVoice(voices, language, voiceName);
  if (!selected.voice) return { error: selected.error ?? "A compatible browser voice is unavailable." };
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = rate;
  utterance.lang = selected.voice.lang;
  utterance.voice = selected.voice;
  utterance.onend = () => onFinish?.();
  utterance.onerror = (event) => onError?.(`Browser speech failed (${event.error}). Check the selected voice and try again.`);
  try {
    window.speechSynthesis.speak(utterance);
  } catch {
    return { error: "The browser could not start speech. Try another voice in Preferences." };
  }
  return { voiceName: selected.voice.name };
}
