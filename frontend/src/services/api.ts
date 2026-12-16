import type { CampusJourneyData, ChatReply, HistoryMessage, SourceReference, VoiceChatReply } from "../types";
import { isValidWav } from "./audio";

const API_ROOT = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");
const HISTORY_LIMIT = 20;
const HISTORY_MESSAGE_LIMIT = 2000; // api.main.HistoryMessage counts Unicode code points.

export class ApiError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
    this.name = "ApiError";
  }
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const data = await response.json() as { detail?: unknown };
    if (typeof data.detail === "string") return data.detail;
  } catch {
    // Use a stable user-facing message when an upstream returns non-JSON.
  }
  const messages: Record<number, string> = {
    400: "The request was incomplete. Please try again.",
    401: "The assistant could not authorize this request.",
    413: "That recording is too large. Please record a shorter question.",
    415: "This audio format is not supported by the server.",
    422: "The request could not be processed. Check the transcript and try again.",
    429: "The service is rate limited. Wait a moment and retry.",
    500: "The assistant encountered a server error.",
    502: "The AI service is temporarily unavailable.",
    503: "The assistant is not ready. Check the backend configuration.",
  };
  return messages[response.status] ?? `The request failed (HTTP ${response.status}).`;
}

async function expectOk(response: Response): Promise<Response> {
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status);
  return response;
}

export function boundHistory(history: HistoryMessage[]): HistoryMessage[] {
  return history.filter((item) =>
    (item.role === "user" || item.role === "assistant") &&
    typeof item.content === "string" && item.content.trim().length > 0,
  ).slice(-HISTORY_LIMIT).map(({ role, content }) => ({
    role,
    content: content.length > HISTORY_MESSAGE_LIMIT
      ? Array.from(content.trim()).slice(0, HISTORY_MESSAGE_LIMIT).join("") : content,
  }));
}

export async function getCampusJourneys(signal?: AbortSignal): Promise<CampusJourneyData> {
  let response: Response;
  try {
    response = await fetch(`${API_ROOT}/api/v1/campus/journeys`, { signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Could not load the campus guide. Check that the assistant backend is running.");
  }
  return await (await expectOk(response)).json() as CampusJourneyData;
}

export function friendlySourceLabel(source: string): string {
  try {
    const url = new URL(source);
    const file = decodeURIComponent(url.pathname.split("/").filter(Boolean).at(-1) ?? "index.html").toLowerCase();
    const knownPages: Record<string, string> = {
      "index.html": "JNNCE home",
      "aboutjnnce.html": "About JNNCE",
      "departments.html": "Departments",
      "ug.html": "Undergraduate programmes",
      "pg.html": "Postgraduate programmes",
      "phd.html": "Research programmes",
      "feepayment.html": "Fee payment",
      "admissioncontact.html": "Admissions help desk",
      "facility.html": "Campus facilities",
      "placement.html": "Training and placement",
    };
    if (knownPages[file]) return knownPages[file];
    if (file.includes("depteee")) return "Department of EEE";
    if (file.includes("deptcse")) return "Department of CSE";
    if (file.includes("deptece")) return "Department of ECE";
    if (file.includes("deptise")) return "Department of ISE";
    if (file.includes("admission")) return "JNNCE Admissions";
    if (file.includes("principal")) return "Principal’s Office";
    if (file.includes("contact")) return "JNNCE Contact Information";
    if (url.hostname.endsWith("jnnce.ac.in")) {
      const slug = file.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim();
      if (slug) return slug.replace(/\b\w/g, (character) => character.toUpperCase());
      return "JNNCE home";
    }
  } catch {
    // A label fallback keeps unknown source identifiers out of the interface.
  }
  return "JNNCE source";
}

/** Both API replies and older saved chats can contain source URLs. */
export function evidenceSources(details?: SourceReference[], sources?: string[]): SourceReference[] {
  const references: SourceReference[] = Array.isArray(details) && details.length
    ? details
    : (Array.isArray(sources) ? sources : []).map((url) => ({
      url, title: friendlySourceLabel(url), domain: "", status: "available",
    }));
  return references.flatMap((reference) => {
    if (!reference || typeof reference.title !== "string") return [];
    if (reference.url === null) return reference.source_label ? [reference] : [];
    try {
      const url = new URL(reference.url);
      if (!["http:", "https:"].includes(url.protocol) || url.username || url.password
        || !/^(?:www\.)?jnnce\.ac\.in$/.test(url.hostname)) return [];
      return [{ ...reference, domain: url.hostname }];
    } catch {
      return [];
    }
  });
}

export async function chat(
  question: string,
  conversationId: string,
  history: HistoryMessage[],
  signal?: AbortSignal,
): Promise<ChatReply> {
  let response: Response;
  try {
    response = await fetch(`${API_ROOT}/api/v1/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: conversationId, history: boundHistory(history) }),
      signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Could not reach the assistant backend. Check that it is running.");
  }
  const reply = await (await expectOk(response)).json() as ChatReply;
  if (typeof reply?.answer !== "string" || !reply.answer.trim() || !Array.isArray(reply.sources)) {
    throw new ApiError("The assistant returned an incomplete reply. Please retry.");
  }
  return reply;
}

function audioFile(blob: Blob): File {
  const mime = blob.type.split(";", 1)[0].toLowerCase();
  const extension = mime.includes("webm") ? "webm" : mime.includes("ogg") ? "ogg" :
    mime.includes("mp4") ? "m4a" : mime.includes("mpeg") ? "mp3" : "wav";
  return new File([blob], `recording.${extension}`, { type: blob.type || "audio/wav" });
}

export async function transcribe(audio: Blob, signal?: AbortSignal): Promise<string> {
  if (!audio.size) throw new ApiError("The recording was empty. Try speaking a little longer.");
  const form = new FormData();
  form.append("audio", audioFile(audio));
  let response: Response;
  try {
    response = await fetch(`${API_ROOT}/api/v1/voice/transcribe`, { method: "POST", body: form, signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Could not upload the recording. Check your connection and retry.");
  }
  const data = await (await expectOk(response)).json() as { text?: string };
  if (!data.text?.trim()) throw new ApiError("No speech was recognized. Try recording again.");
  return data.text.trim();
}

export async function voiceChat(
  audio: Blob,
  conversationId: string,
  history: HistoryMessage[],
): Promise<VoiceChatReply> {
  if (!audio.size) throw new ApiError("The recording was empty. Try speaking a little longer.");
  const form = new FormData();
  form.append("audio", audioFile(audio));
  form.append("conversation_id", conversationId);
  form.append("history", JSON.stringify(boundHistory(history)));
  let response: Response;
  try {
    response = await fetch(`${API_ROOT}/api/v1/voice/chat`, { method: "POST", body: form });
  } catch {
    throw new ApiError("Could not upload the recording. Check your connection and retry.");
  }
  return await (await expectOk(response)).json() as VoiceChatReply;
}

export async function synthesize(text: string, signal?: AbortSignal): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch(`${API_ROOT}/api/v1/voice/synthesize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Server speech is unavailable.");
  }
  await expectOk(response);
  const mime = response.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase();
  if (!mime || !["audio/wav", "audio/x-wav", "audio/wave"].includes(mime)) {
    throw new ApiError("Speech returned an unexpected audio format. Try again or enable browser speech in Preferences.");
  }
  const blob = await response.blob();
  if (!(await isValidWav(blob))) {
    throw new ApiError("Speech returned invalid WAV audio. Try again or enable browser speech in Preferences.");
  }
  return blob;
}

export async function prepareVoiceText(text: string, normalizeNumbers = true, signal?: AbortSignal): Promise<string> {
  let response: Response;
  try {
    response = await fetch(`${API_ROOT}/api/v1/voice/prepare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, normalize_numbers: normalizeNumbers }),
      signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Speech preparation is unavailable.");
  }
  const data = await (await expectOk(response)).json() as { text?: unknown };
  if (typeof data.text !== "string") throw new ApiError("Speech preparation returned an invalid response.");
  return data.text;
}
