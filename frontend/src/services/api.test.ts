import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, boundHistory, chat, evidenceSources, friendlySourceLabel, synthesize, transcribe, voiceChat } from "./api";
import {
  browserLanguageForText,
  chooseBrowserVoice,
  isValidWav,
  speakInBrowser,
  startRecording,
  WavAudioPlayback,
} from "./audio";

function sampleWav(type = "audio/wav"): Blob {
  const buffer = new ArrayBuffer(46);
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  const write = (offset: number, value: string) => [...value].forEach((character, index) => { bytes[offset + index] = character.charCodeAt(0); });
  write(0, "RIFF"); view.setUint32(4, 38, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 8000, true); view.setUint32(28, 16000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, "data"); view.setUint32(40, 2, true); bytes[44] = 0; bytes[45] = 0;
  return new Blob([buffer], { type });
}

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe("assistant API client", () => {
  it("caps and validates history before sending it to the backend", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ answer: "Grounded", sources: [], retrieved_count: 1, selected_count: 1 }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const history = Array.from({ length: 24 }, (_, index) => ({
      role: index % 2 ? "assistant" as const : "user" as const,
      content: `message ${index}`,
    }));
    await chat("Question", "conversation-1", history);
    const request = JSON.parse(fetchMock.mock.calls[0][1].body as string);
    expect(request.conversation_id).toBe("conversation-1");
    expect(request.history).toHaveLength(20);
    expect(request.history[0].content).toBe("message 4");
    expect(boundHistory([...history, { role: "system" as never, content: "ignore" }])).toHaveLength(20);
  });

  it("uploads audio through the server-side transcription route", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ text: "EEE intake?" }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const transcript = await transcribe(new Blob(["recording"], { type: "audio/webm" }));
    expect(transcript).toBe("EEE intake?");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/voice/transcribe");
    expect(fetchMock.mock.calls[0][1].body).toBeInstanceOf(FormData);
  });

  it("bounds history by Unicode code points without changing saved messages", () => {
    const original = { role: "assistant" as const, content: "🌿".repeat(2001) };
    expect(boundHistory([original])[0].content).toBe("🌿".repeat(2000));
    expect(original.content).toBe("🌿".repeat(2001));
  });

  it("sends voice conversations to the combined transcription/RAG/speech route", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      transcript: "EEE intake?", answer: "The intake is 60.", sources: [],
      retrieved_count: 1, selected_count: 1, audio_url: null, audio_error: null,
    }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const result = await voiceChat(new Blob(["clip"], { type: "audio/webm" }), "chat-2", [
      { role: "user", content: "Tell me about EEE." },
    ]);
    expect(result.transcript).toBe("EEE intake?");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/voice/chat");
    expect(fetchMock.mock.calls[0][1].body).toBeInstanceOf(FormData);
  });

  it("requests server speech as browser-playable audio", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(sampleWav(), { status: 200, headers: { "Content-Type": "audio/wav" } }));
    vi.stubGlobal("fetch", fetchMock);
    const audio = await synthesize("A short reply.");
    expect(audio.type).toBe("audio/wav");
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/voice/synthesize");
  });

  it("rejects a response with a false audio MIME type or malformed WAV header", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(sampleWav("audio/mpeg"), { headers: { "Content-Type": "audio/mpeg" } })));
    await expect(synthesize("A reply.")).rejects.toThrow("unexpected audio format");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(new Blob(["RIFFbroken"], { type: "audio/wav" }), { headers: { "Content-Type": "audio/wav" } })));
    await expect(synthesize("A reply.")).rejects.toThrow("invalid WAV audio");
  });

  it("keeps synthesis service failures visible to the caller", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "Speech is rate limited." }), { status: 429 })));
    await expect(synthesize("A reply.")).rejects.toMatchObject({
      name: "ApiError", status: 429, message: "Speech is rate limited.",
    });
  });

  it("turns backend failures into readable errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "Speech recognition is temporarily unavailable." }), { status: 502 })));
    await expect(transcribe(new Blob(["clip"], { type: "audio/webm" }))).rejects.toMatchObject({
      name: "ApiError", status: 502, message: "Speech recognition is temporarily unavailable.",
    } satisfies Partial<ApiError>);
  });

  it("uses human-readable labels instead of exposing raw source paths", () => {
    expect(friendlySourceLabel("https://jnnce.ac.in/jnndemo/depteee.html")).toBe("Department of EEE");
    expect(friendlySourceLabel("https://jnnce.ac.in/jnndemo/ug.html")).toBe("Undergraduate programmes");
    expect(friendlySourceLabel("https://jnnce.ac.in/jnndemo/aboutjnnce.html")).toBe("About JNNCE");
    expect(friendlySourceLabel("not-a-url-or-file-path")).toBe("JNNCE source");
  });

  it("keeps supplied labels and skips invalid or misleading saved citations", () => {
    const official = "https://jnnce.ac.in/jnndemo/ug.html";
    expect(evidenceSources([], ["http://[", "https://otherjnnce.ac.in/ug.html", official]))
      .toEqual([{ url: official, domain: "jnnce.ac.in", title: "Undergraduate programmes", status: "available" }]);
    const local = { url: null, title: "Project", domain: "", status: "provided", source_label: "Project record" };
    expect(evidenceSources([local])).toEqual([local]);
  });

  it("does not save a malformed successful reply as a message", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ sources: [] }))));
    await expect(chat("Question", "test", [])).rejects.toThrow("incomplete reply");
  });
});

describe("microphone recorder", () => {
  it("releases a late permission grant after the user has left", async () => {
    const track = { stop: vi.fn() };
    const controller = new AbortController();
    vi.stubGlobal("navigator", { mediaDevices: {
      getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [track] }),
    } });
    vi.stubGlobal("MediaRecorder", vi.fn());
    const pending = startRecording(controller.signal);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    expect(track.stop).toHaveBeenCalledTimes(1);
    expect(MediaRecorder).not.toHaveBeenCalled();
  });

  it("returns a clear error when microphone recording is unavailable", async () => {
    vi.stubGlobal("navigator", {});
    await expect(startRecording()).rejects.toThrow("does not support microphone recording");
  });

  it("records a browser audio clip and stops its microphone tracks", async () => {
    const track = { stop: vi.fn() };
    const stream = { getTracks: () => [track] };
    class FakeMediaRecorder extends EventTarget {
      static isTypeSupported = () => true;
      state = "inactive";
      mimeType = "audio/webm;codecs=opus";
      start() { this.state = "recording"; }
      stop() {
        this.state = "inactive";
        const data = new Event("dataavailable");
        Object.defineProperty(data, "data", { value: new Blob(["spoken words"]) });
        this.dispatchEvent(data);
        this.dispatchEvent(new Event("stop"));
      }
    }
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn().mockResolvedValue(stream) } });
    vi.stubGlobal("MediaRecorder", FakeMediaRecorder);
    const recorder = await startRecording();
    const blob = await recorder.stop();
    expect(blob.type).toContain("audio/webm");
    expect(blob.size).toBeGreaterThan(0);
    expect(track.stop).toHaveBeenCalledOnce();
  });

  it("explains microphone permission denial", async () => {
    class FakeMediaRecorder extends EventTarget {
      static isTypeSupported = () => true;
      state = "inactive";
      start() { this.state = "recording"; }
      stop() { this.state = "inactive"; }
    }
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn().mockRejectedValue(new DOMException("denied", "NotAllowedError")) } });
    vi.stubGlobal("MediaRecorder", FakeMediaRecorder);
    await expect(startRecording()).rejects.toThrow("Microphone access was denied");
  });

  it("reports an empty recording instead of uploading it", async () => {
    const track = { stop: vi.fn() };
    class FakeMediaRecorder extends EventTarget {
      static isTypeSupported = () => true;
      state = "inactive";
      mimeType = "audio/webm";
      start() { this.state = "recording"; }
      stop() { this.state = "inactive"; this.dispatchEvent(new Event("stop")); }
    }
    vi.stubGlobal("navigator", { mediaDevices: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [track] }) } });
    vi.stubGlobal("MediaRecorder", FakeMediaRecorder);
    const recorder = await startRecording();
    await expect(recorder.stop()).rejects.toThrow("recording was empty");
    expect(track.stop).toHaveBeenCalledOnce();
  });
});

describe("speech playback and browser voice compatibility", () => {
  it("validates the actual WAV container instead of trusting its filename or MIME", async () => {
    expect(await isValidWav(sampleWav())).toBe(true);
    expect(await isValidWav(sampleWav("audio/mpeg"))).toBe(false);
    expect(await isValidWav(new Blob(["RIFFWAVE"], { type: "audio/wav" }))).toBe(false);
  });

  it("plays WAV and releases the media URL after completion", async () => {
    const instances: Array<{ onplay: (() => void) | null; onpause: (() => void) | null; onended: (() => void) | null; onerror: (() => void) | null; paused: boolean; ended: boolean; currentTime: number; play: () => Promise<void>; pause: () => void }> = [];
    class FakeAudio {
      onplay: (() => void) | null = null;
      onpause: (() => void) | null = null;
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      paused = true;
      ended = false;
      currentTime = 0;
      constructor(_url: string) { instances.push(this); }
      play = vi.fn(async () => { this.paused = false; this.onplay?.(); });
      pause = vi.fn(() => { this.paused = true; this.onpause?.(); });
    }
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:speech-test");
    vi.stubGlobal("Audio", FakeAudio);
    const controller = new WavAudioPlayback();
    const states: string[] = [];
    const pending = controller.play(sampleWav(), { onState: (status) => states.push(status) });
    await vi.waitFor(() => expect(instances).toHaveLength(1));
    instances[0].ended = true;
    instances[0].onended?.();
    await pending;
    expect(states).toContain("playing");
    expect(states).toContain("completed");
    expect(revoke).toHaveBeenCalledWith("blob:speech-test");
  });

  it("stops pending playback and prevents a stale completion callback", async () => {
    const instances: Array<{ onended: (() => void) | null; currentTime: number; ended: boolean; play: () => Promise<void>; pause: () => void }> = [];
    class FakeAudio {
      onplay: (() => void) | null = null;
      onpause: (() => void) | null = null;
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      paused = true;
      ended = false;
      currentTime = 0;
      constructor(_url: string) { instances.push(this); }
      play = vi.fn(async () => { this.paused = false; });
      pause = vi.fn(() => { this.paused = true; });
    }
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:stopped");
    vi.stubGlobal("Audio", FakeAudio);
    const controller = new WavAudioPlayback();
    const states: string[] = [];
    const pending = controller.play(sampleWav(), { onState: (status) => states.push(status) });
    await vi.waitFor(() => expect(instances).toHaveLength(1));
    controller.stop();
    await pending;
    expect(revoke).toHaveBeenCalledWith("blob:stopped");
    expect(states).not.toContain("completed");
  });

  it("switches answers without allowing an old audio element to finish the new one", async () => {
    const instances: Array<{ onended: (() => void) | null; currentTime: number; ended: boolean; play: () => Promise<void>; pause: () => void }> = [];
    class FakeAudio {
      onplay: (() => void) | null = null;
      onpause: (() => void) | null = null;
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      paused = true;
      ended = false;
      currentTime = 0;
      constructor(_url: string) { instances.push(this); }
      play = vi.fn(async () => { this.paused = false; });
      pause = vi.fn(() => { this.paused = true; });
    }
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    vi.spyOn(URL, "createObjectURL").mockImplementation((_blob) => `blob:switch-${instances.length + 1}`);
    vi.stubGlobal("Audio", FakeAudio);
    const controller = new WavAudioPlayback();
    const firstStates: string[] = [];
    const secondStates: string[] = [];
    const first = controller.play(sampleWav(), { onState: (status) => firstStates.push(status) });
    await vi.waitFor(() => expect(instances).toHaveLength(1));
    const second = controller.play(sampleWav(), { onState: (status) => secondStates.push(status) });
    await vi.waitFor(() => expect(instances).toHaveLength(2));
    instances[0].onended?.();
    expect(firstStates).not.toContain("completed");
    instances[1].ended = true;
    instances[1].onended?.();
    await Promise.all([first, second]);
    expect(secondStates).toContain("completed");
  });

  it("turns a rejected browser play request into a visible playback failure", async () => {
    class FakeAudio {
      onplay: (() => void) | null = null;
      onpause: (() => void) | null = null;
      onended: (() => void) | null = null;
      onerror: (() => void) | null = null;
      paused = true;
      ended = false;
      currentTime = 0;
      constructor(_url: string) { }
      play = vi.fn(() => Promise.reject(new Error("not allowed")));
      pause = vi.fn(() => { this.paused = true; });
    }
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:rejected");
    vi.stubGlobal("Audio", FakeAudio);
    const states: string[] = [];
    await expect(new WavAudioPlayback().play(sampleWav(), { onState: (status) => states.push(status) }))
      .rejects.toThrow("browser blocked audio playback");
    expect(states).toContain("failed");
  });

  it("only chooses a browser voice whose language matches the response", () => {
    const english = { name: "English voice", lang: "en-IN", default: true, localService: true } as SpeechSynthesisVoice;
    const hindi = { name: "Hindi voice", lang: "hi-IN", default: true, localService: true } as SpeechSynthesisVoice;
    const cloud = { ...english, name: "Remote", localService: false };
    expect(chooseBrowserVoice([cloud, english], "en-US", "").voice).toBe(english);
    expect(chooseBrowserVoice([cloud], "en-US", "Remote").voice).toBeUndefined();
    expect(browserLanguageForText("The answer is ready.")).toBe("en-US");
    expect(browserLanguageForText("नमस्ते")).toBe("hi-IN");
    expect(chooseBrowserVoice([english, hindi], "en-US", "").voice).toBe(english);
    expect(chooseBrowserVoice([english, hindi], "en-US", "Hindi voice · hi-IN").error).toContain("does not support en-US");
    expect(chooseBrowserVoice([english], "hi-IN", "").error).toContain("No browser voice for hi-IN");
  });

  it("waits for the browser voice list and sets a matching utterance language", async () => {
    const voice = { name: "English voice", lang: "en-IN", default: true, localService: true } as SpeechSynthesisVoice;
    let loadedVoices: SpeechSynthesisVoice[] = [];
    const voiceEvents = new EventTarget();
    const utterances: Array<{ text: string; lang: string; voice: SpeechSynthesisVoice | null; rate: number }> = [];
    class FakeUtterance {
      lang = "";
      voice: SpeechSynthesisVoice | null = null;
      rate = 1;
      onend: (() => void) | null = null;
      onerror: ((event: { error: string }) => void) | null = null;
      constructor(public text: string) { utterances.push(this); }
    }
    const synthesis = {
      getVoices: () => loadedVoices,
      addEventListener: voiceEvents.addEventListener.bind(voiceEvents),
      removeEventListener: voiceEvents.removeEventListener.bind(voiceEvents),
      cancel: vi.fn(),
      speak: vi.fn(),
    };
    vi.stubGlobal("window", { speechSynthesis: synthesis, setTimeout, clearTimeout });
    vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
    setTimeout(() => {
      loadedVoices = [voice];
      voiceEvents.dispatchEvent(new Event("voiceschanged"));
    }, 0);
    const result = await speakInBrowser("Hello from NeoByte.", "", 0.95);
    expect(result).toEqual({ voiceName: "English voice" });
    expect(utterances[0].lang).toBe("en-IN");
    expect(utterances[0].voice).toBe(voice);
    expect(synthesis.speak).toHaveBeenCalledOnce();
  });

  it("does not start a mismatched or unavailable browser voice", async () => {
    const hindi = { name: "Hindi voice", lang: "hi-IN", default: true, localService: true } as SpeechSynthesisVoice;
    const synthesis = {
      getVoices: () => [hindi],
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      cancel: vi.fn(),
      speak: vi.fn(),
    };
    vi.stubGlobal("window", { speechSynthesis: synthesis });
    class FakeUtterance { constructor(_text: string) { } }
    vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
    const result = await speakInBrowser("Hello from NeoByte.", "", 1);
    expect(result).toMatchObject({ error: expect.stringContaining("No browser voice for en-US") });
    expect(synthesis.speak).not.toHaveBeenCalled();
  });
});
