import { describe, expect, it } from "vitest";
import {
  STORAGE_KEY,
  conversationAfterDeletion,
  deleteConversationFromHistory,
  readSavedState,
  saveState,
  type ConversationStorage,
} from "./conversationStore";
import type { Conversation, Preferences } from "./types";

class MemoryStorage implements ConversationStorage {
  private values = new Map<string, string>();
  getItem(key: string) { return this.values.get(key) ?? null; }
  setItem(key: string, value: string) { this.values.set(key, value); }
}

const preferences: Preferences = {
  theme: "system", autoPlay: false, voiceConversation: false, ttsEnabled: true,
  browserFallback: true, browserVoice: "", speechRate: 0.95, audience: "",
};

function conversation(id: string, content = `Case-sensitive JNNCE message ${id}`): Conversation {
  return {
    id, title: `Chat ${id}`, updatedAt: Number(id),
    messages: [{ id: `message-${id}`, role: "user", content, createdAt: Number(id) }],
  };
}

describe("conversation history storage", () => {
  it("never replaces an inaccessible, malformed, or newer storage format with defaults", () => {
    const blocked = { getItem() { throw new Error("Storage is unavailable"); } };
    expect(readSavedState(blocked, preferences).readOnly).toBe(true);
    for (const raw of ["{", '{"version":999}', '{"preferences":[]}', '{"conversations":[null]}']) {
      const storage = new MemoryStorage();
      storage.setItem(STORAGE_KEY, raw);
      expect(readSavedState(storage, preferences).readOnly).toBe(true);
      expect(storage.getItem(STORAGE_KEY)).toBe(raw);
    }
  });

  it("deletes one entire conversation while preserving every other chat", () => {
    const original = [conversation("1"), conversation("2"), conversation("3")];
    const remaining = deleteConversationFromHistory(original, "2");
    expect(remaining.map((chat) => chat.id)).toEqual(["1", "3"]);
    expect(remaining.flatMap((chat) => chat.messages).map((message) => message.content))
      .toEqual(["Case-sensitive JNNCE message 1", "Case-sensitive JNNCE message 3"]);
    expect(original).toHaveLength(3);
  });

  it("persists a deletion across a saved-state reload and keeps message casing", () => {
    const storage = new MemoryStorage();
    const saved = [conversation("1", "Temporary chat with distinct content"), conversation("2", "Dr. H.B. Suresh leads EEE at JNNCE.")];
    saveState(storage, saved, preferences);
    const firstLoad = readSavedState(storage, preferences);
    saveState(storage, deleteConversationFromHistory(firstLoad.conversations, "1"), firstLoad.preferences);
    const reloaded = readSavedState(storage, preferences);
    expect(reloaded.conversations.map((chat) => chat.id)).toEqual(["2"]);
    expect(reloaded.conversations[0].messages[0].content).toBe("Dr. H.B. Suresh leads EEE at JNNCE.");
    expect(storage.getItem(STORAGE_KEY)).not.toContain("Temporary chat with distinct content");
  });

  it("moves away from a deleted current conversation but preserves selection for other deletions", () => {
    const remaining = [conversation("1"), conversation("3")];
    expect(conversationAfterDeletion("2", "2", remaining)).toEqual({
      currentId: "1", deletedCurrent: true, activeView: "chat",
    });
    expect(conversationAfterDeletion("1", "2", remaining)).toEqual({
      currentId: "1", deletedCurrent: false, activeView: null,
    });
  });

  it("returns to the start view when deleting the last chat", () => {
    expect(conversationAfterDeletion("2", "2", [])).toEqual({
      currentId: "", deletedCurrent: true, activeView: "start",
    });
  });
});
