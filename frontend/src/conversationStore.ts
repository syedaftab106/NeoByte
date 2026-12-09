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
}

export function readSavedState(
  storage: Pick<ConversationStorage, "getItem">,
  defaultPreferences: Preferences,
): SavedState {
  try {
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return { conversations: [], preferences: defaultPreferences };
    const parsed = JSON.parse(raw) as Partial<{
      version: number;
      conversations: Conversation[];
      preferences: Preferences;
    }>;
    const preferences = { ...defaultPreferences, ...(parsed.preferences ?? {}) };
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
    return { conversations: [], preferences: defaultPreferences };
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
