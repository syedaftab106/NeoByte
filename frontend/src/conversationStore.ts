import type { Conversation, Preferences } from "./types";

export const STORAGE_KEY = "jnnce-assistant-v1";
export const STORAGE_VERSION = 3;

export interface ConversationStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface SavedState {
  conversations: Conversation[];
  preferences: Preferences;
  readOnly?: boolean;
}

function validConversation(chat: Conversation): boolean {
  return Boolean(chat && typeof chat.id === "string" && typeof chat.title === "string"
    && Array.isArray(chat.messages) && chat.messages.every((message) =>
      message && typeof message.id === "string" && typeof message.content === "string"
      && (message.role === "assistant" || message.role === "user")
      && Number.isFinite(new Date(message.createdAt).getTime())
      && (message.sources == null || (Array.isArray(message.sources) && message.sources.every((url) => typeof url === "string")))
      && (message.sourceDetails == null || (Array.isArray(message.sourceDetails) && message.sourceDetails.every((source) =>
        source && typeof source.title === "string" && (source.url == null || typeof source.url === "string"))))));
}

export function readSavedState(
  storage: Pick<ConversationStorage, "getItem">,
  defaultPreferences: Preferences,
): SavedState {
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (raw === null) return { conversations: [], preferences: defaultPreferences };
    const parsed = JSON.parse(raw) as Partial<{
      version: number;
      conversations: Conversation[];
      preferences: Preferences;
    }>;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)
      || !Number.isInteger(parsed.version ?? 1) || (parsed.version ?? 1) > STORAGE_VERSION
      || (parsed.preferences !== undefined && (!parsed.preferences || typeof parsed.preferences !== "object" || Array.isArray(parsed.preferences)))
      || (parsed.conversations !== undefined && (!Array.isArray(parsed.conversations) || !parsed.conversations.every(validConversation)))) {
      return { conversations: [], preferences: defaultPreferences, readOnly: true };
    }
    const preferences = { ...defaultPreferences, ...parsed.preferences };
    for (const key of Object.keys(defaultPreferences) as (keyof Preferences)[]) {
      if (typeof preferences[key] !== typeof defaultPreferences[key]) {
        return { conversations: [], preferences: defaultPreferences, readOnly: true };
      }
    }
    // Browser fallback was disabled by default in v1. Enable it once for
    // existing users so speech remains available while server TTS is offline.
    if ((parsed.version ?? 1) < 2) preferences.browserFallback = true;
    return {
      conversations: Array.isArray(parsed.conversations)
        ? parsed.conversations.slice(0, 30).map((conversation) => ({ ...conversation, pinned: conversation.pinned === true }))
        : [],
      preferences,
    };
  } catch {
    // Preserve unreadable data for recovery. Never overwrite it with defaults.
    return { conversations: [], preferences: defaultPreferences, readOnly: true };
  }
}

export function saveState(
  storage: Pick<ConversationStorage, "setItem">,
  conversations: Conversation[],
  preferences: Preferences,
): void {
  storage.setItem(STORAGE_KEY, JSON.stringify({
    version: STORAGE_VERSION,
    conversations: conversations.slice(0, 30).map((conversation) => ({
      ...conversation,
      pinned: conversation.pinned === true,
      messages: conversation.messages.slice(-60),
    })),
    preferences,
  }));
}

export function deleteConversationFromHistory(
  conversations: Conversation[],
  conversationId: string,
): Conversation[] {
  return conversations.filter((conversation) => conversation.id !== conversationId);
}

export function conversationAfterDeletion(
  currentId: string,
  deletedId: string,
  remaining: Conversation[],
): { currentId: string; deletedCurrent: boolean; activeView: "chat" | "start" | null } {
  if (currentId !== deletedId) return { currentId, deletedCurrent: false, activeView: null };
  const next = remaining.find((conversation) => conversation.messages.length > 0);
  return {
    currentId: next?.id ?? "",
    deletedCurrent: true,
    activeView: next ? "chat" : "start",
  };
}
