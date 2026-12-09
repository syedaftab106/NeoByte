import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { domAnimation, LazyMotion, MotionConfig } from "motion/react";
import { ApiError, boundHistory, chat, friendlySourceLabel, getCampusJourneys, prepareVoiceText, synthesize, transcribe } from "./services/api";
import {
  browserLanguageForText,
  browserVoiceKey,
  cleanSpeechTextLocally,
  speakInBrowser,
  startRecording,
  WavAudioPlayback,
  type AudioPlaybackStatus,
  type RecorderSession,
} from "./services/audio";
import { AdmissionsGuide, CampusLaunchpad, DepartmentExplorer, EMPTY_KIOSK_ADMISSIONS_PLAN, KioskLaunchpad } from "./CampusJourneys";
import { AboutNeoByte } from "./AboutNeoByte";
import { SidebarUtilities } from "./SidebarUtilities";
import type { KioskAdmissionsPlan } from "./CampusJourneys";
import MessageContent from "./MessageContent";
import type { AudienceRole, CampusJourneyData, Conversation, HistoryMessage, Message, Preferences, SourceReference } from "./types";
import {
  conversationAfterDeletion,
  deleteConversationFromHistory,
  readSavedState,
  saveState,
} from "./conversationStore";

const DEFAULT_PREFERENCES: Preferences = {
  theme: "system", autoPlay: false, voiceConversation: false, ttsEnabled: true,
  browserFallback: true, browserVoice: "", speechRate: 0.95, audience: "",
};
type SpeechStatus = AudioPlaybackStatus | "loading" | "stopped";
interface SpeechFeedback {
  messageId: string;
  status: SpeechStatus;
  mode?: "server" | "browser";
  error?: string;
  note?: string;
}
type AppView = "start" | "chat" | "admissions" | "department" | "about";
type KioskWakeLockSentinel = {
  release: () => Promise<void>;
  addEventListener: (type: "release", listener: () => void) => void;
};
type KioskWakeLockNavigator = Navigator & {
  wakeLock?: { request: (type: "screen") => Promise<KioskWakeLockSentinel> };
};
const KIOSK_IDLE_MS = 180_000;
const KIOSK_WARNING_MS = 20_000;
const KIOSK_RECORDING_MAX_MS = 90_000;
function id(): string {
  return crypto.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function Icon({ name }: { name: "new" | "settings" | "send" | "mic" | "stop" | "copy" | "sound" | "menu" | "close" | "spark" | "retry" | "trash" | "sidebar" | "search" | "more" }) {
  const paths: Record<typeof name, string> = {
    new: "M12 5v14M5 12h14",
    settings: "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Zm0-5v2m0 14v2m9-9h-2M5 12H3m15.36-6.36-1.42 1.42M7.05 16.95l-1.42 1.42m12.73 0-1.42-1.42M7.05 7.05 5.63 5.63",
    send: "M22 2 11 13M22 2l-7 20-4-9-9-4 20-7Z",
    mic: "M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Zm7 10a7 7 0 0 1-14 0m7 7v3m-4 0h8",
    stop: "M6 6h12v12H6z",
    copy: "M8 8h12v12H8zM4 16V4h12",
    sound: "M11 5 6 9H3v6h3l5 4V5Zm4 4a5 5 0 0 1 0 6m3-9a9 9 0 0 1 0 12",
    menu: "M4 6h16M4 12h16M4 18h16",
    close: "M18 6 6 18M6 6l12 12",
    spark: "m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Zm7 12 .9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15Z",
    retry: "M20 7v5h-5M4 17v-5h5M5.6 9A7 7 0 0 1 18 6l2 2M4 16l2 2a7 7 0 0 0 12.4-3",
    trash: "M3 6h18m-2 0-.9 14H5.9L5 6m4 0V4h6v2m-5 4v6m4-6v6",
    sidebar: "M4 5h16v14H4zM9 5v14m4-10 3 3-3 3",
    search: "m20 20-4.5-4.5M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0Z",
    more: "M5 12h.01M12 12h.01M19 12h.01",
  };
  return <svg aria-hidden="true" viewBox="0 0 24 24" className="icon" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]} /></svg>;
}

function formatTime(value: number): string {
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(value);
}

function formatSourceDate(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value.length === 10 ? `${value}T00:00:00` : value);
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", year: "numeric" }).format(date);
}

function sourceNeedsRecheck(value: string | null | undefined): boolean {
  if (!value) return false;
  const date = new Date(value.length === 10 ? `${value}T00:00:00` : value);
  return !Number.isNaN(date.getTime()) && (Date.now() - date.getTime()) / 86_400_000 > 120;
}

type EvidenceNextStep =
  { title: string; description: string; label: string; view: "admissions" | "department" };

function nextStepForEvidence(sources: SourceReference[], question: string, answer: string): EvidenceNextStep | null {
  const unresolvedAnswer = /(?:i (?:do not|don't|don’t) have (?:any )?(?:reliable )?(?:information|answer)|available jnnce (?:website )?information does not provide a clear answer|(?:could not|couldn't|couldn’t) find a reliable answer|no matching (?:information|record))/i.test(answer);
  if (!sources.length || !question.trim() || unresolvedAnswer) return null;
  const admissionsIntent = /\b(admission|apply|application|eligibility|fees?|cet|comedk|entry route|program(?:me)?s?|courses?)\b/i.test(question);
  const admissionsEvidence = sources.some((source) => {
    const description = `${source.category ?? ""} ${source.title}`.toLowerCase();
    return description.includes("admission") || description.includes("eligibility") || description.includes("undergraduate programme") || description.includes("fee guidance");
  });
  if (admissionsIntent && admissionsEvidence) {
    return {
      title: "Continue with your application plan",
      description: "Choose a programme and entry route, then keep a source-linked checklist.",
      label: "Open Plan with Neo",
      view: "admissions" as const,
    };
  }
  const departmentIntent = /\b(eee|electrical|electronics|department|labs?|laboratories|faculty|placements?|research|student strength|facilities)\b/i.test(question);
  const departmentEvidence = sources.some((source) =>
    (source.category ?? "").toLowerCase().startsWith("eee_") || /\bEEE\b/i.test(source.title),
  );
  if (departmentIntent && departmentEvidence) {
    return {
      title: "Explore the EEE department",
      description: "Browse the department’s people, labs, research and student life.",
      label: "Explore EEE",
      view: "department" as const,
    };
  }
  return null;
}

export default function App() {
  const initial = useMemo(() => readSavedState(localStorage, DEFAULT_PREFERENCES), []);
  const [conversations, setConversations] = useState(initial.conversations);
  const [preferences, setPreferences] = useState(initial.preferences);
  const [currentId, setCurrentId] = useState(initial.conversations[0]?.id ?? "");
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState("");
  const [recording, setRecording] = useState(false);
  const [recordError, setRecordError] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [mobileNav, setMobileNav] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => {
    try { return localStorage.getItem("neobyte.sidebar-collapsed") === "true"; }
    catch { return false; }
  });
  const [conversationSearch, setConversationSearch] = useState("");
  const [openConversationMenuId, setOpenConversationMenuId] = useState("");
  const [renamingConversationId, setRenamingConversationId] = useState("");
  const [conversationTitleDraft, setConversationTitleDraft] = useState("");
  const [activeView, setActiveView] = useState<AppView>(initial.conversations[0]?.messages.length ? "chat" : "start");
  const [journeyData, setJourneyData] = useState<CampusJourneyData | null>(null);
  const [journeyError, setJourneyError] = useState("");
  const [journeyLoading, setJourneyLoading] = useState(false);
  const [journeyReload, setJourneyReload] = useState(0);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [speechFeedback, setSpeechFeedback] = useState<SpeechFeedback | null>(null);
  const [showLatestButton, setShowLatestButton] = useState(false);
  const [kioskMode, setKioskMode] = useState(false);
  const [kioskAudience, setKioskAudience] = useState<AudienceRole | "">("");
  const [kioskPlan, setKioskPlan] = useState<KioskAdmissionsPlan>(() => ({ ...EMPTY_KIOSK_ADMISSIONS_PLAN, saved: {} }));
  const [kioskWarning, setKioskWarning] = useState(false);
  const [kioskCountdown, setKioskCountdown] = useState(20);
  const [kioskFullscreen, setKioskFullscreen] = useState(false);
  const [kioskWakeLock, setKioskWakeLock] = useState(false);
  const [kioskNotice, setKioskNotice] = useState("");
  const kioskSnapshotRef = useRef<{ currentId: string; activeView: AppView; preferences: Preferences } | null>(null);
  const kioskConversationIdRef = useRef("");
  const kioskModeRef = useRef(false);
  const discardedKioskConversationIdsRef = useRef(new Set<string>());
  const kioskResetRef = useRef<() => void>(() => undefined);
  const kioskContinueRef = useRef<HTMLButtonElement>(null);
  const kioskHeadingRef = useRef<HTMLHeadingElement>(null);
  const kioskReturnFocusRef = useRef<HTMLElement | null>(null);
  const homeBrandRef = useRef<HTMLButtonElement>(null);
  const wakeLockRef = useRef<KioskWakeLockSentinel | null>(null);
  const recordingRef = useRef<RecorderSession | null>(null);
  const pendingQuestionsRef = useRef<string[]>([]);
  const restoreComposerFocusRef = useRef(false);
  const shouldAutoScrollRef = useRef(true);
  const autoScrollTargetRef = useRef(false);
  const audioPlaybackRef = useRef(new WavAudioPlayback());
  const speechAbortRef = useRef<AbortController | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const playbackRequestRef = useRef(0);
  const chatAreaRef = useRef<HTMLElement>(null);
  const textAreaRef = useRef<HTMLTextAreaElement>(null);
  const settingsPanelRef = useRef<HTMLElement>(null);
  const settingsCloseRef = useRef<HTMLButtonElement>(null);
  const settingsReturnFocusRef = useRef<HTMLElement | null>(null);
  const mobileMenuButtonRef = useRef<HTMLButtonElement>(null);
  const mobileCloseButtonRef = useRef<HTMLButtonElement>(null);
  const newConversationButtonRef = useRef<HTMLButtonElement>(null);
  const conversationActionToggleRefs = useRef(new Map<string, HTMLButtonElement>());
  const conversationOpenButtonRefs = useRef(new Map<string, HTMLButtonElement>());
  const conversationRenameInputRefs = useRef(new Map<string, HTMLInputElement>());
  const conversationSearchInputRef = useRef<HTMLInputElement>(null);

  const current = conversations.find((conversation) => conversation.id === currentId);
  const messages = current?.messages ?? [];
  const emptyState = messages.length === 0;
  const showCampusStart = activeView === "start";
  const playingId = speechFeedback && ["loading", "playing", "paused"].includes(speechFeedback.status)
    ? speechFeedback.messageId : "";
  const playbackPaused = speechFeedback?.status === "paused";

  useEffect(() => {
    if (!(["admissions", "department", "about"] as AppView[]).includes(activeView) || journeyData) return;
    const controller = new AbortController();
    setJourneyLoading(true);
    setJourneyError("");
    void getCampusJourneys(controller.signal).then(setJourneyData).catch((error: unknown) => {
      if (error instanceof DOMException && error.name === "AbortError") return;
      setJourneyError(error instanceof ApiError ? error.message : "The campus guide could not be loaded.");
    }).finally(() => {
      if (!controller.signal.aborted) setJourneyLoading(false);
    });
    return () => controller.abort();
  }, [activeView, journeyData, journeyReload]);

  useEffect(() => {
    if (!kioskMode) saveState(localStorage, conversations, preferences);
  }, [conversations, preferences, kioskMode]);

  useEffect(() => {
    try { localStorage.setItem("neobyte.sidebar-collapsed", String(sidebarCollapsed)); }
    catch { /* Keep the current session usable when browser storage is unavailable. */ }
  }, [sidebarCollapsed]);

  useEffect(() => {
    if (!openConversationMenuId) return;
    function handleConversationMenuKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        setOpenConversationMenuId("");
        window.requestAnimationFrame(() => conversationActionToggleRefs.current.get(openConversationMenuId)?.focus());
      }
    }
    function handleConversationMenuPointerDown(event: PointerEvent) {
      const target = event.target;
      if (!(target instanceof Node)) return;
      const row = [...document.querySelectorAll<HTMLElement>("[data-conversation-id]")]
        .find((element) => element.dataset.conversationId === openConversationMenuId);
      if (row && !row.contains(target)) setOpenConversationMenuId("");
    }
    window.addEventListener("keydown", handleConversationMenuKeyDown);
    window.addEventListener("pointerdown", handleConversationMenuPointerDown);
    return () => {
      window.removeEventListener("keydown", handleConversationMenuKeyDown);
      window.removeEventListener("pointerdown", handleConversationMenuPointerDown);
    };
  }, [openConversationMenuId]);

  useEffect(() => {
    if (!kioskMode) return;
    const handleFullscreenChange = () => setKioskFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", handleFullscreenChange);
    handleFullscreenChange();
    return () => document.removeEventListener("fullscreenchange", handleFullscreenChange);
  }, [kioskMode]);

  useEffect(() => {
    if (!kioskMode) return;
    const frame = window.requestAnimationFrame(() => {
      if (activeView === "start") kioskHeadingRef.current?.focus();
      else if (activeView === "admissions" || activeView === "department" || activeView === "about") {
        document.querySelector<HTMLElement>(".journey-page-heading h1, .journey-load-error h1")?.focus();
      } else if (activeView === "chat") textAreaRef.current?.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [kioskMode, activeView, journeyData, journeyLoading]);

  useEffect(() => {
    if (!kioskMode) return;
    const handleVisibilityChange = () => {
      if (document.visibilityState === "visible" && !wakeLockRef.current) void acquireKioskWakeLock();
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => document.removeEventListener("visibilitychange", handleVisibilityChange);
  }, [kioskMode]);

  useEffect(() => {
    if (!kioskMode || busy || recording || playingId || kioskWarning) return;
    const events: Array<"pointerdown" | "keydown" | "touchstart" | "wheel" | "scroll"> = ["pointerdown", "keydown", "touchstart", "wheel", "scroll"];
    let timer = window.setTimeout(() => setKioskWarning(true), KIOSK_IDLE_MS);
    const resetIdleTimer = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => setKioskWarning(true), KIOSK_IDLE_MS);
    };
    for (const event of events) window.addEventListener(event, resetIdleTimer, { passive: true });
    return () => {
      window.clearTimeout(timer);
      for (const event of events) window.removeEventListener(event, resetIdleTimer);
    };
  }, [kioskMode, busy, recording, playingId, kioskWarning]);

  useEffect(() => {
    if (!kioskMode || !recording) return;
    const timeout = window.setTimeout(() => {
      cancelRecording();
      setRecordError("Voice recording stopped after 90 seconds. Start again when you are ready.");
    }, KIOSK_RECORDING_MAX_MS);
    return () => window.clearTimeout(timeout);
  }, [kioskMode, recording]);

  useEffect(() => {
    if (!kioskMode || !kioskWarning) return;
    setKioskCountdown(KIOSK_WARNING_MS / 1000);
    const startedAt = Date.now();
    const interval = window.setInterval(() => {
      const remaining = Math.max(0, Math.ceil((KIOSK_WARNING_MS - (Date.now() - startedAt)) / 1000));
      setKioskCountdown(remaining);
    }, 250);
    const timeout = window.setTimeout(() => kioskResetRef.current(), KIOSK_WARNING_MS);
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    kioskReturnFocusRef.current = previousFocus;
    window.requestAnimationFrame(() => kioskContinueRef.current?.focus());

    function trapDialogFocus(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        setKioskWarning(false);
        return;
      }
      if (event.key !== "Tab") return;
      const actions = [kioskContinueRef.current, document.querySelector<HTMLButtonElement>(".kiosk-reset-button")].filter((button): button is HTMLButtonElement => Boolean(button));
      if (!actions.length) return;
      const first = actions[0];
      const last = actions[actions.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    window.addEventListener("keydown", trapDialogFocus);
    return () => {
      window.clearInterval(interval);
      window.clearTimeout(timeout);
      window.removeEventListener("keydown", trapDialogFocus);
      if (previousFocus?.isConnected) previousFocus.focus();
    };
  }, [kioskMode, kioskWarning]);

  useEffect(() => {
    document.documentElement.dataset.theme = preferences.theme;
    const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
    const syncThemeColor = (systemDark = systemTheme.matches) => {
      const isDark = preferences.theme === "dark" || (preferences.theme === "system" && systemDark);
      document.querySelector('meta[name="theme-color"]')?.setAttribute("content", isDark ? "#181c19" : "#f5f6f2");
    };
    const handleSystemThemeChange = (event: MediaQueryListEvent) => syncThemeColor(event.matches);
    syncThemeColor();
    systemTheme.addEventListener("change", handleSystemThemeChange);
    return () => systemTheme.removeEventListener("change", handleSystemThemeChange);
  }, [preferences.theme]);

  useEffect(() => {
    const element = chatAreaRef.current;
    if (!element || activeView !== "chat") return;
    const area: HTMLElement = element;
    const frame = window.requestAnimationFrame(() => {
      if (!shouldAutoScrollRef.current) return;
      const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      autoScrollTargetRef.current = true;
      area.scrollTo({ top: area.scrollHeight, behavior: reducedMotion ? "auto" : "smooth" });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [messages.length, busy, stage, activeView]);

  useEffect(() => {
    const element = chatAreaRef.current;
    if (!element) return;
    const area: HTMLElement = element;

    function updateScrollState() {
      const distanceToBottom = area.scrollHeight - area.clientHeight - area.scrollTop;
      const nearBottom = distanceToBottom < 96;
      setShowLatestButton((visible) => visible === !nearBottom ? visible : !nearBottom);
      if (nearBottom) {
        shouldAutoScrollRef.current = true;
        autoScrollTargetRef.current = false;
      } else if (!autoScrollTargetRef.current) {
        shouldAutoScrollRef.current = false;
      }
    }

    function noteManualScroll() {
      autoScrollTargetRef.current = false;
      if (area.scrollHeight - area.clientHeight - area.scrollTop >= 96) {
        shouldAutoScrollRef.current = false;
      }
    }

    area.addEventListener("scroll", updateScrollState, { passive: true });
    area.addEventListener("wheel", noteManualScroll, { passive: true });
    area.addEventListener("touchstart", noteManualScroll, { passive: true });
    area.addEventListener("pointerdown", noteManualScroll, { passive: true });
    return () => {
      area.removeEventListener("scroll", updateScrollState);
      area.removeEventListener("wheel", noteManualScroll);
      area.removeEventListener("touchstart", noteManualScroll);
      area.removeEventListener("pointerdown", noteManualScroll);
    };
  }, []);

  useEffect(() => {
    shouldAutoScrollRef.current = true;
    autoScrollTargetRef.current = false;
    setShowLatestButton(false);
    const area = chatAreaRef.current;
    if (!area) return;
    if (activeView !== "chat") {
      area.scrollTop = 0;
      return;
    }
    const frame = window.requestAnimationFrame(() => { area.scrollTop = area.scrollHeight; });
    return () => window.cancelAnimationFrame(frame);
  }, [currentId, activeView]);

  useEffect(() => {
    const textarea = textAreaRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    const maxHeight = 160;
    textarea.style.height = `${Math.min(textarea.scrollHeight, maxHeight)}px`;
    textarea.style.overflowY = textarea.scrollHeight > maxHeight ? "auto" : "hidden";
  }, [input]);

  useEffect(() => {
    if (!showSettings) return;
    settingsReturnFocusRef.current = document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null;
    window.requestAnimationFrame(() => settingsCloseRef.current?.focus());

    function handleDialogKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        setShowSettings(false);
        return;
      }
      if (event.key !== "Tab") return;
      const panel = settingsPanelRef.current;
      if (!panel) return;
      const focusable = Array.from(panel.querySelectorAll<HTMLElement>(
        'button:not(:disabled), input:not(:disabled), select:not(:disabled), [tabindex]:not([tabindex="-1"])',
      ));
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }

    window.addEventListener("keydown", handleDialogKeyDown);
    return () => {
      window.removeEventListener("keydown", handleDialogKeyDown);
      settingsReturnFocusRef.current?.focus();
      settingsReturnFocusRef.current = null;
    };
  }, [showSettings]);

  useEffect(() => {
    if (!mobileNav) return;
    window.requestAnimationFrame(() => mobileCloseButtonRef.current?.focus());
    function handleMenuKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMobileNav(false);
        window.requestAnimationFrame(() => mobileMenuButtonRef.current?.focus());
      }
    }
    window.addEventListener("keydown", handleMenuKeyDown);
    return () => {
      window.removeEventListener("keydown", handleMenuKeyDown);
      mobileMenuButtonRef.current?.focus();
    };
  }, [mobileNav]);

  useEffect(() => {
    if (!("speechSynthesis" in window)) return;
    const updateVoices = () => setVoices(window.speechSynthesis.getVoices());
    updateVoices();
    window.speechSynthesis.addEventListener("voiceschanged", updateVoices);
    return () => window.speechSynthesis.removeEventListener("voiceschanged", updateVoices);
  }, []);

  useEffect(() => () => {
    recordingRef.current?.cancel();
    speechAbortRef.current?.abort();
    audioPlaybackRef.current.stop();
    window.speechSynthesis?.cancel();
  }, []);

  function setPreference<K extends keyof Preferences>(key: K, value: Preferences[K]) {
    setPreferences((previous) => ({ ...previous, [key]: value }));
  }

  function scrollToLatest() {
    const area = chatAreaRef.current;
    if (!area) return;
    shouldAutoScrollRef.current = true;
    autoScrollTargetRef.current = true;
    setShowLatestButton(false);
    area.scrollTo({
      top: area.scrollHeight,
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
    });
  }

  function ensureConversation(firstQuestion?: string): Conversation {
    const existing = conversations.find((conversation) => conversation.id === currentId);
    if (existing) return existing;
    const created: Conversation = {
      id: id(),
      title: firstQuestion?.slice(0, 52) || "New conversation",
      updatedAt: Date.now(),
      messages: [],
    };
    setCurrentId(created.id);
    setConversations((previous) => [created, ...previous].slice(0, 30));
    return created;
  }

  function appendMessages(conversationId: string, additions: Message[]) {
    setConversations((previous) => {
      if (discardedKioskConversationIdsRef.current.has(conversationId)
        || (kioskModeRef.current && kioskConversationIdRef.current !== conversationId)) return previous;
      const found = previous.some((conversation) => conversation.id === conversationId);
      if (!found) {
        const created: Conversation = {
          id: conversationId,
          title: additions.find((message) => message.role === "user")?.content.slice(0, 52) || "New conversation",
          updatedAt: Date.now(),
          messages: additions,
        };
        return [created, ...previous].slice(0, 30);
      }
      return previous.map((conversation) => conversation.id === conversationId
        ? {
          ...conversation,
          title: conversation.messages.length === 0
            ? additions.find((message) => message.role === "user")?.content.slice(0, 52) || conversation.title
            : conversation.title,
          updatedAt: Date.now(),
          messages: [...conversation.messages, ...additions].slice(-60),
        }
        : conversation).sort((a, b) => b.updatedAt - a.updatedAt);
    });
  }

  function historyFor(conversation: Conversation): HistoryMessage[] {
    return boundHistory(conversation.messages.map(({ role, content }) => ({ role, content })));
  }

  function stopPlayback() {
    const previous = speechFeedback;
    playbackRequestRef.current += 1;
    speechAbortRef.current?.abort();
    speechAbortRef.current = null;
    audioPlaybackRef.current.stop();
    window.speechSynthesis?.cancel();
    if (previous && ["loading", "playing", "paused"].includes(previous.status)) {
      setSpeechFeedback({ messageId: previous.messageId, status: "stopped", mode: previous.mode });
    }
  }

  function togglePlayback() {
    if (!playingId) return;
    if (speechFeedback?.mode === "browser" && "speechSynthesis" in window) {
      if (playbackPaused) {
        window.speechSynthesis.resume();
        setSpeechFeedback((state) => state ? { ...state, status: "playing" } : state);
      } else {
        window.speechSynthesis.pause();
        setSpeechFeedback((state) => state ? { ...state, status: "paused" } : state);
      }
    } else if (playbackPaused) {
      void audioPlaybackRef.current.resume().then(() => {
        setSpeechFeedback((state) => state ? { ...state, status: "playing" } : state);
      }).catch(() => setSpeechFeedback((state) => state ? {
        ...state, status: "failed", error: "Audio could not resume. Press Listen to try again.",
      } : state));
    } else {
      audioPlaybackRef.current.pause();
    }
  }

  async function playAnswer(text: string, messageId: string) {
    stopPlayback();
    const requestId = playbackRequestRef.current;
    const isCurrentRequest = () => requestId === playbackRequestRef.current;
    const report = (status: SpeechStatus, fields: Partial<SpeechFeedback> = {}) => {
      if (isCurrentRequest()) setSpeechFeedback({ messageId, status, ...fields });
    };
    setRecordError("");
    setSpeechFeedback({ messageId, status: "loading", mode: preferences.ttsEnabled ? "server" : "browser" });

    let serverError = "";
    if (preferences.ttsEnabled) {
      const controller = new AbortController();
      speechAbortRef.current = controller;
      try {
        const blob = await synthesize(text, controller.signal);
        if (!isCurrentRequest()) return;
        speechAbortRef.current = null;
        await audioPlaybackRef.current.play(blob, {
          onState: (status, error) => report(status, { mode: "server", error }),
        });
        return;
      } catch (error) {
        if (!isCurrentRequest() || (error instanceof DOMException && error.name === "AbortError")) return;
        serverError = error instanceof Error ? error.message : "Server speech could not be generated.";
      } finally {
        if (speechAbortRef.current === controller) speechAbortRef.current = null;
      }
    } else {
      serverError = "Server speech is switched off in Preferences.";
    }

    if (!preferences.browserFallback) {
      report("failed", {
        mode: preferences.ttsEnabled ? "server" : "browser",
        error: `${serverError} To use an installed browser voice, enable browser speech fallback in Preferences.`,
      });
      return;
    }

    const language = browserLanguageForText(text);
    const browserNotice = serverError
      ? `Server speech did not work (${serverError}); using a matching browser voice because fallback is enabled.`
      : "Using browser speech because server speech is switched off.";
    report("loading", { mode: "browser", note: browserNotice });
    let spokenText = cleanSpeechTextLocally(text);
    try {
      spokenText = await prepareVoiceText(text, language === "en-US");
    } catch {
      // The explicit browser fallback remains available when the backend is offline.
    }
    if (!isCurrentRequest()) return;
    const browserController = new AbortController();
    speechAbortRef.current = browserController;
    let browserResult: Awaited<ReturnType<typeof speakInBrowser>>;
    try {
      browserResult = await speakInBrowser(
        spokenText,
        preferences.browserVoice,
        preferences.speechRate,
        () => report("completed", { mode: "browser", note: browserNotice }),
        (error) => report("failed", { mode: "browser", error: `${browserNotice} ${error}` }),
        browserController.signal,
      );
    } catch {
      browserResult = { error: "Browser speech could not be started. Check the selected voice and try again." };
    } finally {
      if (speechAbortRef.current === browserController) speechAbortRef.current = null;
    }
    if (!isCurrentRequest()) return;
    if ("error" in browserResult) {
      report("failed", {
        mode: "browser",
        error: `${browserNotice} ${browserResult.error}`,
      });
      return;
    }
    report("playing", { mode: "browser", note: `${browserNotice} Voice: ${browserResult.voiceName}.` });
  }

  async function sendQuestion(question = input, existingUserMessage?: Message, clearComposer = true) {
    const trimmed = question.trim();
    if (!trimmed || busy) return;
    setActiveView("chat");
    restoreComposerFocusRef.current = true;
    const conversation = ensureConversation(trimmed);
    const userMessage: Message = existingUserMessage ?? {
      id: id(), role: "user", content: trimmed, createdAt: Date.now(),
    };
    const oldHistory = historyFor(conversation);
    appendMessages(conversation.id, [userMessage]);
    if (clearComposer) setInput("");
    setBusy(true);
    window.requestAnimationFrame(() => textAreaRef.current?.focus({ preventScroll: true }));
    setStage("Neo is thinking…");
    setRecordError("");
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const result = await chat(trimmed, conversation.id, oldHistory, controller.signal);
      const reply: Message = {
        id: id(), role: "assistant", content: result.answer,
        sources: result.sources, sourceDetails: result.source_details, createdAt: Date.now(),
      };
      appendMessages(conversation.id, [reply]);
      if (preferences.autoPlay) void playAnswer(reply.content, reply.id);
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      const failure: Message = {
        id: id(), role: "assistant",
        content: error instanceof ApiError ? error.message : "The assistant could not complete this request.",
        createdAt: Date.now(), error: true,
      };
      appendMessages(conversation.id, [failure]);
    } finally {
      abortRef.current = null;
      setBusy(false);
      setStage("");
    }
  }

  useEffect(() => {
    if (busy || recording) return;
    const nextQuestion = pendingQuestionsRef.current.shift();
    if (nextQuestion) {
      void sendQuestion(nextQuestion, undefined, false);
      return;
    }
    if (restoreComposerFocusRef.current) {
      restoreComposerFocusRef.current = false;
      window.requestAnimationFrame(() => textAreaRef.current?.focus({ preventScroll: true }));
    }
  }, [busy, recording, sendQuestion]);

  async function regenerate(messageIndex: number) {
    const previousUser = [...messages.slice(0, messageIndex)].reverse().find((message) => message.role === "user");
    if (!previousUser || busy) return;
    setConversations((items) => items.map((conversation) => conversation.id === currentId
      ? { ...conversation, messages: conversation.messages.slice(0, messageIndex) }
      : conversation));
    const selected = current;
    if (!selected) return;
    restoreComposerFocusRef.current = true;
    const history = boundHistory(selected.messages.slice(0, messageIndex)
      .filter((message) => message.id !== previousUser.id)
      .map(({ role, content }) => ({ role, content })));
    setBusy(true);
    window.requestAnimationFrame(() => textAreaRef.current?.focus({ preventScroll: true }));
    setStage("Neo is thinking…");
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const result = await chat(previousUser.content, selected.id, history, controller.signal);
      const reply: Message = { id: id(), role: "assistant", content: result.answer, sources: result.sources, sourceDetails: result.source_details, createdAt: Date.now() };
      appendMessages(selected.id, [reply]);
      if (preferences.autoPlay) void playAnswer(reply.content, reply.id);
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      appendMessages(selected.id, [{
        id: id(), role: "assistant", content: error instanceof ApiError ? error.message : "The assistant could not complete this request.", createdAt: Date.now(), error: true,
      }]);
    } finally {
      abortRef.current = null;
      setBusy(false);
      setStage("");
    }
  }

  async function toggleRecording() {
    setRecordError("");
    if (recordingRef.current) {
      const active = recordingRef.current;
      recordingRef.current = null;
      setRecording(false);
      setStage("Transcribing your recording…");
      setBusy(true);
      let controller = new AbortController();
      abortRef.current = controller;
      try {
        const clip = await active.stop();
        if (!preferences.voiceConversation) {
          const transcript = await transcribe(clip, controller.signal);
          setInput(transcript);
          setStage("");
          setBusy(false);
          textAreaRef.current?.focus();
          return;
        }
        const conversation = ensureConversation("Voice conversation");
        const oldHistory = historyFor(conversation);
        setStage("Transcribing your recording…");
        const transcript = await transcribe(clip, controller.signal);
        controller = new AbortController();
        abortRef.current = controller;
        const userMessage: Message = {
          id: id(), role: "user", content: transcript, transcript, createdAt: Date.now(),
        };
        appendMessages(conversation.id, [userMessage]);
        setStage("Neo is thinking…");
        const result = await chat(transcript, conversation.id, oldHistory, controller.signal);
        abortRef.current = null;
        const reply: Message = { id: id(), role: "assistant", content: result.answer, sources: result.sources, sourceDetails: result.source_details, createdAt: Date.now() };
        appendMessages(conversation.id, [reply]);
        setStage("Speaking the answer…");
        await playAnswer(reply.content, reply.id);
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setRecordError(error instanceof ApiError || error instanceof Error ? error.message : "Voice input failed. Please try again.");
      } finally {
        abortRef.current = null;
        setBusy(false);
        setStage("");
      }
      return;
    }
    if (busy) return;
    try {
      recordingRef.current = await startRecording();
      setRecording(true);
      setStage("Listening… press the microphone again to finish");
    } catch (error) {
      setRecordError(error instanceof Error ? error.message : "Microphone could not be started.");
      setStage("");
    }
  }

  function cancelRecording() {
    recordingRef.current?.cancel();
    recordingRef.current = null;
    setRecording(false);
    setStage("");
    setRecordError("");
  }

  function submitCurrentInput() {
    const trimmed = input.trim();
    if (!trimmed || recording) return;
    if (busy) {
      pendingQuestionsRef.current.push(trimmed);
      setInput("");
      textAreaRef.current?.focus({ preventScroll: true });
      return;
    }
    void sendQuestion();
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    submitCurrentInput();
  }

  function inputKeyDown(event: ReactKeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitCurrentInput();
    }
  }

  function newConversation() {
    if (recordingRef.current) cancelRecording();
    stopPlayback();
    const created: Conversation = { id: id(), title: "New conversation", updatedAt: Date.now(), messages: [] };
    setConversations((previous) => [created, ...previous].slice(0, 30));
    setCurrentId(created.id);
    setInput("");
    setActiveView("start");
    setMobileNav(false);
  }

  function navigateToView(view: AppView) {
    stopPlayback();
    setActiveView(view);
    setMobileNav(false);
    if (chatAreaRef.current) chatAreaRef.current.scrollTop = 0;
  }

  function askFromJourney(question: string) {
    setActiveView("chat");
    void sendQuestion(question);
  }

  function setAudience(audience: AudienceRole) {
    setPreference("audience", audience);
  }

  async function acquireKioskWakeLock() {
    const api = (navigator as KioskWakeLockNavigator).wakeLock;
    if (!api || document.visibilityState !== "visible") {
      if (!api) setKioskNotice((notice) => notice || "This browser cannot keep the screen awake. Keep the display powered during use.");
      return;
    }
    try {
      const sentinel = await api.request("screen");
      wakeLockRef.current = sentinel;
      setKioskWakeLock(true);
      sentinel.addEventListener("release", () => {
        if (wakeLockRef.current === sentinel) {
          wakeLockRef.current = null;
          setKioskWakeLock(false);
        }
      });
    } catch {
      setKioskWakeLock(false);
      setKioskNotice((notice) => notice || "Screen wake lock is unavailable. Keep the display powered during use.");
    }
  }

  function enterKioskMode() {
    if (busy || recording || kioskMode) return;
    stopPlayback();
    setSpeechFeedback(null);
    kioskModeRef.current = true;
    kioskSnapshotRef.current = { currentId, activeView, preferences: { ...preferences } };
    kioskReturnFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const session: Conversation = { id: id(), title: "Temporary kiosk session", updatedAt: Date.now(), messages: [] };
    kioskConversationIdRef.current = session.id;
    setConversations((previous) => [session, ...previous]);
    setCurrentId(session.id);
    setActiveView("start");
    setPreferences((previous) => ({ ...previous, voiceConversation: false, autoPlay: false, ttsEnabled: true, browserFallback: true, browserVoice: "", speechRate: 0.95, audience: "" }));
    setKioskAudience("");
    setKioskPlan({ ...EMPTY_KIOSK_ADMISSIONS_PLAN, saved: {} });
    setKioskWarning(false);
    setKioskNotice("");
    setInput("");
    setStage("");
    setRecordError("");
    setKioskWakeLock(false);
    setKioskFullscreen(false);
    setShowSettings(false);
    setMobileNav(false);
    setKioskMode(true);

    const requestFullscreen = document.documentElement.requestFullscreen;
    if (requestFullscreen) {
      void requestFullscreen.call(document.documentElement).catch(() => {
        setKioskNotice("Full screen is unavailable here. Use the browser’s full-screen option for a kiosk display.");
      });
    } else {
      setKioskNotice("Full screen is unavailable here. Use the browser’s full-screen option for a kiosk display.");
    }
    void acquireKioskWakeLock();
  }

  function resetKioskSession() {
    const previousId = kioskConversationIdRef.current;
    if (previousId) discardedKioskConversationIdsRef.current.add(previousId);
    const session: Conversation = { id: id(), title: "Temporary kiosk session", updatedAt: Date.now(), messages: [] };
    kioskConversationIdRef.current = session.id;
    pendingQuestionsRef.current = [];
    setConversations((previous) => [session, ...previous.filter((conversation) => conversation.id !== previousId)]);
    setCurrentId(session.id);
    setActiveView("start");
    setPreferences((previous) => ({ ...previous, voiceConversation: false, autoPlay: false, ttsEnabled: true, browserFallback: true, browserVoice: "", speechRate: 0.95, audience: "" }));
    setKioskAudience("");
    setKioskPlan({ ...EMPTY_KIOSK_ADMISSIONS_PLAN, saved: {} });
    setInput("");
    setKioskWarning(false);
    setStage("");
    setRecordError("");
    stopPlayback();
    setSpeechFeedback(null);
    window.requestAnimationFrame(() => kioskHeadingRef.current?.focus());
  }
  kioskResetRef.current = resetKioskSession;

  function exitKioskMode() {
    const temporaryId = kioskConversationIdRef.current;
    if (temporaryId) discardedKioskConversationIdsRef.current.add(temporaryId);
    const snapshot = kioskSnapshotRef.current;
    if (recordingRef.current) cancelRecording();
    abortRef.current?.abort();
    abortRef.current = null;
    pendingQuestionsRef.current = [];
    stopPlayback();
    setBusy(false);
    setStage("");
    setRecordError("");
    setSpeechFeedback(null);
    setInput("");
    setKioskWarning(false);
    kioskModeRef.current = false;
    setKioskMode(false);
    setKioskAudience("");
    setKioskPlan({ ...EMPTY_KIOSK_ADMISSIONS_PLAN, saved: {} });
    setConversations((previous) => previous.filter((conversation) => conversation.id !== temporaryId));
    setCurrentId(snapshot?.currentId ?? "");
    setActiveView(snapshot?.activeView ?? "start");
    if (snapshot) setPreferences(snapshot.preferences);
    kioskConversationIdRef.current = "";
    kioskSnapshotRef.current = null;
    const sentinel = wakeLockRef.current;
    wakeLockRef.current = null;
    setKioskWakeLock(false);
    if (sentinel) void sentinel.release().catch(() => undefined);
    if (document.fullscreenElement && document.exitFullscreen) void document.exitFullscreen().catch(() => undefined);
    window.requestAnimationFrame(() => {
      if (kioskReturnFocusRef.current?.isConnected) kioskReturnFocusRef.current.focus();
      else homeBrandRef.current?.focus();
      kioskReturnFocusRef.current = null;
    });
  }

  function deleteConversation(conversationId: string): boolean {
    const target = conversations.find((conversation) => conversation.id === conversationId);
    if (!target) return false;
    const title = target.title || "this conversation";
    if (!window.confirm(`Delete “${title}” and all of its messages from this browser? This cannot be undone.`)) return false;

    const remaining = deleteConversationFromHistory(conversations, conversationId);
    const selection = conversationAfterDeletion(currentId, conversationId, remaining);
    if (selection.deletedCurrent) {
      abortRef.current?.abort();
      abortRef.current = null;
      pendingQuestionsRef.current = [];
      cancelRecording();
      stopPlayback();
      setBusy(false);
      setStage("");
      setInput("");
      setCurrentId(selection.currentId);
      setActiveView(selection.activeView ?? "start");
    }
    setConversations(remaining);
    setShowSettings(false);
    return true;
  }

  function toggleConversationMenu(conversationId: string) {
    setOpenConversationMenuId((openId) => openId === conversationId ? "" : conversationId);
  }

  function toggleConversationPinned(conversationId: string) {
    setConversations((previous) => previous.map((conversation) => conversation.id === conversationId
      ? { ...conversation, pinned: conversation.pinned !== true }
      : conversation));
    setOpenConversationMenuId("");
    window.requestAnimationFrame(() => conversationActionToggleRefs.current.get(conversationId)?.focus());
  }

  function startConversationRename(conversation: Conversation) {
    setOpenConversationMenuId("");
    setConversationTitleDraft(conversation.title || "New conversation");
    setRenamingConversationId(conversation.id);
    window.requestAnimationFrame(() => {
      const field = conversationRenameInputRefs.current.get(conversation.id);
      field?.focus();
      field?.select();
    });
  }

  function cancelConversationRename(conversationId: string) {
    setRenamingConversationId("");
    setConversationTitleDraft("");
    window.requestAnimationFrame(() => conversationActionToggleRefs.current.get(conversationId)?.focus());
  }

  function saveConversationRename(event: FormEvent, conversationId: string) {
    event.preventDefault();
    const title = conversationTitleDraft.trim().slice(0, 100);
    if (!title) {
      conversationRenameInputRefs.current.get(conversationId)?.focus();
      return;
    }
    setConversations((previous) => previous.map((conversation) => conversation.id === conversationId ? { ...conversation, title } : conversation));
    setRenamingConversationId("");
    setConversationTitleDraft("");
    window.requestAnimationFrame(() => {
      const actionToggle = conversationActionToggleRefs.current.get(conversationId);
      if (actionToggle?.isConnected) actionToggle.focus();
      else conversationSearchInputRef.current?.focus();
    });
  }

  function deleteConversationFromMenu(conversationId: string) {
    setOpenConversationMenuId("");
    const deleted = deleteConversation(conversationId);
    if (!deleted) {
      window.requestAnimationFrame(() => conversationActionToggleRefs.current.get(conversationId)?.focus());
      return;
    }
    const nextCurrent = currentId === conversationId
      ? conversations.find((conversation) => conversation.id !== conversationId && conversation.messages.length > 0)?.id ?? ""
      : currentId;
    window.requestAnimationFrame(() => {
      const target = nextCurrent ? conversationOpenButtonRefs.current.get(nextCurrent) : null;
      (target ?? newConversationButtonRef.current)?.focus();
    });
  }

  function clearCurrent() {
    if (current) deleteConversation(current.id);
  }

  function clearAll() {
    stopPlayback();
    setConversations([]);
    setCurrentId("");
    setShowSettings(false);
  }

  async function copyText(text: string): Promise<boolean> {
    try {
      await navigator.clipboard.writeText(text);
      setRecordError("Copied to clipboard.");
      window.setTimeout(() => setRecordError(""), 1800);
      return true;
    } catch {
      setRecordError("Clipboard access is unavailable in this browser.");
      return false;
    }
  }

  const sortedConversations = [...conversations].filter((conversation) => conversation.messages.length > 0).sort((a, b) => b.updatedAt - a.updatedAt);
  const normalizedConversationSearch = conversationSearch.trim().toLowerCase();
  const matchingConversations = sortedConversations.filter((conversation) => {
    if (!normalizedConversationSearch) return true;
    const searchableText = `${conversation.title} ${conversation.messages.map((message) => message.content).join(" ")}`.toLowerCase();
    return searchableText.includes(normalizedConversationSearch);
  });
  const pinnedConversations = matchingConversations.filter((conversation) => conversation.pinned === true);
  const recentConversations = matchingConversations.filter((conversation) => conversation.pinned !== true);

  function renderConversation(conversation: Conversation) {
    const conversationTitle = conversation.title || "New conversation";
    const menuIsOpen = openConversationMenuId === conversation.id;
    const isRenaming = renamingConversationId === conversation.id;
    return <div key={conversation.id} data-conversation-id={conversation.id} className={`conversation-row ${conversation.id === currentId && activeView === "chat" ? "active" : ""}`}>
      <div className="conversation-row-main">
        {isRenaming
          ? <form className="conversation-rename-form" onSubmit={(event) => saveConversationRename(event, conversation.id)}>
            <input
              ref={(element) => { if (element) conversationRenameInputRefs.current.set(conversation.id, element); else conversationRenameInputRefs.current.delete(conversation.id); }}
              aria-label={`Rename “${conversationTitle}” conversation`}
              maxLength={100}
              value={conversationTitleDraft}
              onChange={(event) => setConversationTitleDraft(event.target.value)}
              onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); cancelConversationRename(conversation.id); } }}
            />
            <button type="submit" className="conversation-rename-save" disabled={!conversationTitleDraft.trim()}>Save</button>
            <button type="button" className="conversation-rename-cancel" onClick={() => cancelConversationRename(conversation.id)}>Cancel</button>
          </form>
          : <>
            <button
              ref={(element) => { if (element) conversationOpenButtonRefs.current.set(conversation.id, element); else conversationOpenButtonRefs.current.delete(conversation.id); }}
              type="button"
              aria-current={conversation.id === currentId && activeView === "chat" ? "page" : undefined}
              className="conversation-item"
              title={conversationTitle}
              onClick={() => { stopPlayback(); setOpenConversationMenuId(""); setCurrentId(conversation.id); setActiveView("chat"); setMobileNav(false); }}
            >
              <span className="conversation-dot" />
              <span className="conversation-title">{conversationTitle}</span>
            </button>
            <button
              ref={(element) => { if (element) conversationActionToggleRefs.current.set(conversation.id, element); else conversationActionToggleRefs.current.delete(conversation.id); }}
              type="button"
              className="conversation-actions-toggle"
              aria-label={`Actions for “${conversationTitle}”`}
              aria-expanded={menuIsOpen}
              aria-controls={menuIsOpen ? `conversation-actions-${conversation.id}` : undefined}
              title={`Actions for “${conversationTitle}”`}
              onClick={() => toggleConversationMenu(conversation.id)}
            ><Icon name="more" /></button>
          </>}
      </div>
      {menuIsOpen && !isRenaming && <div id={`conversation-actions-${conversation.id}`} className="conversation-actions-panel" role="group" aria-label={`Actions for “${conversationTitle}”`}>
        <button type="button" onClick={() => startConversationRename(conversation)}>Rename</button>
        <button type="button" onClick={() => toggleConversationPinned(conversation.id)}>{conversation.pinned === true ? "Unpin conversation" : "Pin conversation"}</button>
        <button type="button" className="conversation-delete-action" onClick={() => deleteConversationFromMenu(conversation.id)}>Delete conversation</button>
      </div>}
    </div>;
  }

  return (
    <MotionConfig reducedMotion="user" transition={{ duration: 0.24, ease: "easeOut" }}>
    <LazyMotion features={domAnimation} strict>
    <div className={`app-shell ${kioskMode ? "kiosk-mode" : ""} ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      {!kioskMode && mobileNav && <button type="button" aria-label="Close navigation" className="mobile-scrim" onClick={() => setMobileNav(false)} />}
      {!kioskMode && <aside id="conversation-sidebar" className={`sidebar ${mobileNav ? "sidebar-open" : ""}`} aria-label="Conversation navigation">
        <div className="sidebar-header">
          <span className="sidebar-heading">Navigation</span>
          <button ref={mobileCloseButtonRef} className="icon-button close-mobile" aria-label="Close navigation" onClick={() => setMobileNav(false)}><Icon name="close" /></button>
        </div>
        <button ref={newConversationButtonRef} className="new-chat-button" onClick={newConversation}><Icon name="new" /><span>New conversation</span></button>
        <div className="sidebar-label">CAMPUS JOURNEYS</div>
        <nav className="campus-sidebar-nav" aria-label="Campus journeys">
          <button type="button" aria-current={activeView === "start" ? "page" : undefined} className={activeView === "start" ? "active" : ""} onClick={() => navigateToView("start")}><span className="campus-nav-index">N</span><span>Campus start</span></button>
          <button type="button" aria-current={activeView === "admissions" ? "page" : undefined} className={activeView === "admissions" ? "active" : ""} onClick={() => navigateToView("admissions")}><span className="campus-nav-index">01</span><span>Plan with Neo</span></button>
          <button type="button" aria-current={activeView === "department" ? "page" : undefined} className={activeView === "department" ? "active" : ""} onClick={() => navigateToView("department")}><span className="campus-nav-index">02</span><span>Explore EEE</span></button>
        </nav>
        <div className="conversation-search" role="search" aria-label="Search conversation history">
          <Icon name="search" />
          <input ref={conversationSearchInputRef} type="text" inputMode="search" aria-label="Search conversations" placeholder="Search chats" value={conversationSearch} onChange={(event) => setConversationSearch(event.target.value)} />
          {conversationSearch && <button type="button" className="clear-conversation-search" aria-label="Clear conversation search" onClick={() => { setConversationSearch(""); window.requestAnimationFrame(() => conversationSearchInputRef.current?.focus()); }}><Icon name="close" /></button>}
        </div>
        <p className="sr-only" aria-live="polite" aria-atomic="true">{conversationSearch.trim() ? `${matchingConversations.length} conversations found.` : ""}</p>
        <div className="conversation-list">
          {sortedConversations.length === 0
            ? <p className="empty-history">Your conversations will appear here.</p>
              : matchingConversations.length === 0
                ? <p className="empty-history" role="status">No conversations match “{conversationSearch.trim()}”.</p>
                : <>
                  {pinnedConversations.length > 0 && <section className="conversation-list-group" aria-label="Pinned conversations">
                    <h2 className="conversation-group-label">PINNED</h2>
                    {pinnedConversations.map(renderConversation)}
                  </section>}
                  {recentConversations.length > 0 && <section className="conversation-list-group" aria-label={normalizedConversationSearch ? "Matching recent conversations" : "Recent conversations"}>
                    <h2 className="conversation-group-label">{normalizedConversationSearch ? "MATCHING CHATS" : "RECENT"}</h2>
                    {recentConversations.map(renderConversation)}
                  </section>}
                </>}
        </div>
        <div className="sidebar-bottom">
          <div className="privacy-note"><span className="privacy-dot" /> Conversations stay in this browser</div>
          <SidebarUtilities aboutActive={activeView === "about"} onAbout={() => navigateToView("about")} onPreferences={() => setShowSettings(true)} />
          <div className="user-chip"><div className="user-avatar">N</div><div><strong>Neo</strong><span>JNNCE AI assistant</span></div></div>
        </div>
      </aside>}

      <main className="main-panel">
        <header className="topbar">
          {!kioskMode && <button ref={mobileMenuButtonRef} className="icon-button nav-toggle" aria-label="Open navigation" aria-expanded={mobileNav} onClick={() => setMobileNav(true)}><Icon name="menu" /></button>}
          {!kioskMode && <button type="button" className="icon-button desktop-sidebar-toggle" aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"} title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"} aria-expanded={!sidebarCollapsed} aria-controls="conversation-sidebar" onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}><Icon name="sidebar" /></button>}
          <button ref={homeBrandRef} type="button" className="topbar-brand" aria-label="NeoByte home" onClick={() => navigateToView("start")}>
            <img src="/neobyte-ribbon-logo.png" alt="" />
            <span className="topbar-brand-copy"><strong>NeoByte</strong><span>{kioskMode ? "Public campus kiosk" : "JNNCE campus assistant"}</span></span>
          </button>
          <div className="topbar-title"><span className="topbar-kicker">JAWAHARLAL NEHRU NATIONAL COLLEGE OF ENGINEERING</span><span>{kioskMode ? "Campus information kiosk" : activeView === "admissions" ? "Admissions guide" : activeView === "department" ? "EEE department explorer" : activeView === "about" ? "About Us" : activeView === "start" ? "Your campus, made easier" : "Campus assistant"}</span></div>
          <div className="topbar-actions">
            <div className="mode-switch" role="group" aria-label="Conversation mode">
              <button aria-pressed={!preferences.voiceConversation} className={!preferences.voiceConversation ? "selected" : ""} onClick={() => setPreference("voiceConversation", false)}>Text</button>
              <button aria-pressed={preferences.voiceConversation} className={preferences.voiceConversation ? "selected" : ""} onClick={() => setPreference("voiceConversation", true)}><Icon name="mic" /> Voice</button>
            </div>
            {kioskMode
              ? <button type="button" className="kiosk-exit-button" onClick={exitKioskMode}>Exit kiosk</button>
              : <button className="icon-button top-settings" aria-label="Open preferences" onClick={() => setShowSettings(true)}><Icon name="settings" /></button>}
          </div>
        </header>

        <section ref={chatAreaRef} className="chat-area" aria-label={kioskMode ? "Campus kiosk content" : "Conversation"} tabIndex={0}>
          {kioskMode && <div className="kiosk-status-strip"><span><i className={kioskWakeLock ? "kiosk-status-dot kiosk-status-active" : "kiosk-status-dot"} />{kioskWakeLock ? "Screen held awake" : "Public kiosk session · no local chat history saved"}</span><span>{kioskNotice || (kioskFullscreen ? "Full screen · press Esc to restore browser controls" : "Use browser full-screen controls")}</span></div>}
          {showCampusStart ? (kioskMode
            ? <KioskLaunchpad headingRef={kioskHeadingRef} audience={kioskAudience} onAudienceChange={setKioskAudience} onNavigate={navigateToView} onAsk={askFromJourney} />
            : <CampusLaunchpad audience={preferences.audience} onAudienceChange={setAudience} onNavigate={navigateToView} onAsk={askFromJourney} onEnterKiosk={enterKioskMode} />)
          : activeView === "about" ? (
            journeyLoading ? <div className="journey-loading" role="status"><span className="activity-pulse" aria-hidden="true"><i /><i /><i /></span><strong>Loading project information…</strong></div>
              : journeyError ? <div className="journey-load-error" role="alert"><p className="eyebrow">PROJECT INFORMATION UNAVAILABLE</p><h1 tabIndex={-1}>About Us could not load.</h1><p>{journeyError}</p><button type="button" className="ask-neo-button" onClick={() => { setJourneyData(null); setJourneyReload((value) => value + 1); }}>Try again ↻</button></div>
                : journeyData ? <AboutNeoByte data={journeyData.about} onBack={() => navigateToView("start")} /> : null
          ) : activeView === "admissions" || activeView === "department" ? (
            journeyLoading ? <div className="journey-loading" role="status"><span className="activity-pulse" aria-hidden="true"><i /><i /><i /></span><strong>Gathering the campus records…</strong><span>Loading official JNNCE information for this guide.</span></div>
              : journeyError ? <div className="journey-load-error" role="alert"><p className="eyebrow">CAMPUS RECORDS UNAVAILABLE</p><h1 tabIndex={-1}>This guide could not load.</h1><p>{journeyError}</p><button type="button" className="ask-neo-button" onClick={() => { setJourneyData(null); setJourneyReload((value) => value + 1); }}>Try again ↻</button></div>
                : journeyData ? activeView === "admissions"
                  ? <AdmissionsGuide data={{ undergraduate: journeyData.undergraduate, postgraduate: journeyData.postgraduate }} audience={kioskMode ? kioskAudience : preferences.audience} onAsk={askFromJourney} onBack={() => navigateToView("start")} ephemeral={kioskMode} ephemeralPlan={kioskMode ? kioskPlan : undefined} onEphemeralPlanChange={kioskMode ? setKioskPlan : undefined} />
                  : <DepartmentExplorer data={journeyData.eee} onAsk={askFromJourney} onBack={() => navigateToView("start")} />
                  : null
          ) : (
            <div className="message-column">
              {messages.map((message, index) => {
                const messageSpeech = speechFeedback?.messageId === message.id ? speechFeedback : null;
                const speechActive = playingId === message.id;
                const sourceDetails: SourceReference[] = message.sourceDetails?.length
                  ? message.sourceDetails
                  : (message.sources ?? []).map((url) => ({ url, title: friendlySourceLabel(url), domain: new URL(url, window.location.href).hostname, status: "available" }));
                const precedingUserQuestion = messages.slice(0, index).reverse().find((prior) => prior.role === "user")?.content ?? "";
                const nextStep = message.role === "assistant" && !message.error ? nextStepForEvidence(sourceDetails, precedingUserQuestion, message.content) : null;
                return <article key={message.id} className={`message message-${message.role} ${message.error ? "message-error" : ""}`}>
                  {message.role === "assistant" && <div className="assistant-avatar" aria-hidden="true">N</div>}
                  <div className="message-content">
                    <div className="message-meta"><strong>{message.role === "user" ? "You" : "Neo"}</strong><time>{formatTime(message.createdAt)}</time>{message.transcript && <span className="transcript-tag">Voice transcript</span>}</div>
                    <div className={`message-text ${message.role === "assistant" ? "message-markdown" : ""}`}>
                      {message.role === "assistant" ? <MessageContent text={message.content} onCopy={copyText} /> : message.content}
                    </div>
                    {sourceDetails.length > 0 && <details className="source-details evidence-panel"><summary><span className="source-check">✓</span> Evidence used <span className="source-count">{sourceDetails.length}</span></summary><p className="evidence-disclaimer">{sourceDetails.some((source) => !source.url) ? "Retrieved records show their supplied source labels. Open an official link when one is available." : "Retrieved passages come from these records. Open the official page to confirm the latest details."}</p><ul>{sourceDetails.map((source) => <li key={`${source.url ?? source.source_label ?? "source"}:${source.title}`}>
                      {source.url ? <a href={source.url} target="_blank" rel="noreferrer"><strong>{source.title}</strong><span className="source-domain"> · {source.domain}</span><span aria-hidden="true"> ↗</span></a> : <div className="local-source-label"><strong>{source.title}</strong><span className="source-domain"> · {source.source_label ?? "Local project record"}</span></div>}
                      {source.excerpt && <blockquote className="evidence-excerpt"><span>Retrieved passage</span><p>{source.excerpt}</p></blockquote>}
                      {source.data_as_of && <small className={sourceNeedsRecheck(source.data_as_of) ? "evidence-date evidence-date-recheck" : "evidence-date"}>{sourceNeedsRecheck(source.data_as_of) ? "Reconfirm current details · information dated " : "Information dated "}{formatSourceDate(source.data_as_of)}</small>}
                      {!source.data_as_of && source.checked_at && <small className="evidence-date">Page last checked {formatSourceDate(source.checked_at)}</small>}
                      {source.status === "stale" && <small className="source-stale-note">Saved page; last refresh could not reach this URL.</small>}
                    </li>)}</ul></details>}
                    {nextStep && <section className="answer-next-step" aria-label="Suggested next step">
                      <div className="answer-next-step-mark" aria-hidden="true">↗</div>
                      <div className="answer-next-step-copy"><span className="section-kicker">NEXT STEP</span><strong>{nextStep.title}</strong><p>{nextStep.description}</p></div>
                      <button type="button" onClick={() => navigateToView(nextStep.view)}>{nextStep.label}<span aria-hidden="true"> →</span></button>
                    </section>}
                    {message.role === "assistant" && !message.error && <div className="message-tools">
                      <button onClick={() => void copyText(message.content)} aria-label="Copy response"><Icon name="copy" /> Copy</button>
                      <button disabled={speechActive && messageSpeech?.status === "loading"} onClick={() => speechActive ? togglePlayback() : void playAnswer(message.content, message.id)} aria-label={speechActive ? playbackPaused ? "Resume speech" : "Pause speech" : "Read response aloud"}><Icon name="sound" /> {speechActive ? messageSpeech?.status === "loading" ? "Preparing…" : playbackPaused ? "Resume" : "Pause" : messageSpeech?.status === "completed" ? "Play again" : "Listen"}</button>
                      {speechActive && <button onClick={stopPlayback} aria-label="Stop speech"><Icon name="stop" /> Stop</button>}
                      <button onClick={() => void regenerate(index)} disabled={busy} aria-label="Regenerate response"><Icon name="retry" /> Regenerate</button>
                    </div>}
                    {message.role === "assistant" && message.error && <div className="message-tools"><button onClick={() => void regenerate(index)} disabled={busy} aria-label="Retry request"><Icon name="retry" /> Retry</button></div>}
                    {messageSpeech && <div className={`speech-feedback speech-${messageSpeech.status}`} role={messageSpeech.status === "failed" ? "alert" : "status"} aria-live="polite">
                      <strong>{messageSpeech.status === "loading" ? "Preparing speech…" : messageSpeech.status === "playing" ? "Speaking" : messageSpeech.status === "paused" ? "Paused" : messageSpeech.status === "stopped" ? "Playback stopped" : messageSpeech.status === "completed" ? "Finished reading" : "Speech could not play"}</strong>
                      {messageSpeech.note && <span>{messageSpeech.note}</span>}
                      {messageSpeech.error && <span>{messageSpeech.error}</span>}
                    </div>}
                  </div>
                  {message.role === "user" && <div className="user-avatar" aria-hidden="true">You</div>}
                </article>;
              })}
              {busy && <div className="activity-row" role="status" aria-live="polite"><span className="activity-pulse" aria-hidden="true"><i /><i /><i /></span><span>{stage || "Neo is thinking…"}</span><button onClick={() => { if (abortRef.current) abortRef.current.abort(); else { stopPlayback(); setBusy(false); setStage(""); } }} className="stop-generation">Stop</button></div>}
            </div>
          )}
          {showLatestButton && activeView === "chat" && !emptyState && <button type="button" className="jump-latest" onClick={scrollToLatest}>Jump to latest <span aria-hidden="true">↓</span></button>}
        </section>

        <footer className="composer-wrap">
          {(recordError || stage) && <div className={`status-line ${recordError && !stage ? "status-error" : ""}`} role="status"><span className="status-indicator" />{stage || recordError}</div>}
          <form className="composer" onSubmit={submit}>
              <textarea
              ref={textAreaRef}
              value={input}
              onChange={(event) => setInput(event.target.value.slice(0, 2000))}
              onKeyDown={inputKeyDown}
              placeholder={preferences.voiceConversation ? "Message Neo or start a voice conversation…" : "Ask Neo anything…"}
              aria-label="Message Neo"
              maxLength={2000}
              rows={1}
              disabled={recording}
            />
            <div className="composer-actions">
              <div className="composer-hint">{busy ? "Neo is thinking · Enter queues your next message" : "Enter to send · Shift + Enter for a new line"} <span>{input.length > 1800 ? `${input.length}/2000` : ""}</span></div>
              <div className="composer-buttons">
                {recording && <button type="button" className="cancel-recording" onClick={cancelRecording}>Cancel</button>}
                <button type="button" className={`mic-button ${recording ? "is-recording" : ""}`} onClick={() => void toggleRecording()} disabled={busy && !recording} aria-pressed={recording} aria-label={recording ? "Stop recording" : "Start voice input"} title={recording ? "Stop recording" : "Start voice input"}><Icon name={recording ? "stop" : "mic"} />{recording && <span className="recording-ring" />}</button>
                <button className="send-button" type="submit" disabled={!input.trim() || busy || recording} aria-label="Send message"><Icon name="send" /></button>
              </div>
            </div>
          </form>
          <p className="composer-disclaimer">{kioskMode ? "Check the linked official records for current details. This kiosk session will clear after inactivity." : "For current college details, check the cited official pages or contact JNNCE."}</p>
        </footer>
      </main>

      {kioskMode && kioskWarning && <div className="kiosk-warning-backdrop">
        <section className="kiosk-warning-dialog" role="alertdialog" aria-modal="true" aria-labelledby="kiosk-timeout-heading" aria-describedby="kiosk-timeout-description">
          <p className="section-kicker">PUBLIC KIOSK PRIVACY</p>
          <h2 id="kiosk-timeout-heading">End this session?</h2>
          <p id="kiosk-timeout-description">This screen will clear in <strong aria-hidden="true">{kioskCountdown}</strong> <span aria-hidden="true">seconds</span><span className="sr-only">20 seconds unless you choose to continue</span> so the next visitor can start fresh.</p>
          <div className="kiosk-warning-actions">
            <button ref={kioskContinueRef} type="button" className="kiosk-continue-button" onClick={() => setKioskWarning(false)}>Continue session</button>
            <button type="button" className="kiosk-reset-button" onClick={resetKioskSession}>Clear this session now</button>
          </div>
        </section>
      </div>}

      {showSettings && <div className="settings-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) setShowSettings(false); }}>
        <section ref={settingsPanelRef} className="settings-panel" role="dialog" aria-modal="true" aria-labelledby="settings-heading">
          <div className="settings-header"><div><p className="eyebrow">PERSONALIZE NEOBYTE</p><h2 id="settings-heading">Preferences</h2></div><button ref={settingsCloseRef} className="icon-button" onClick={() => setShowSettings(false)} aria-label="Close preferences"><Icon name="close" /></button></div>
          <div className="settings-section"><h3>Appearance</h3><div className="theme-options" role="group" aria-label="Theme"><button aria-pressed={preferences.theme === "light"} className={preferences.theme === "light" ? "chosen" : ""} onClick={() => setPreference("theme", "light")}>Light</button><button aria-pressed={preferences.theme === "dark"} className={preferences.theme === "dark" ? "chosen" : ""} onClick={() => setPreference("theme", "dark")}>Dark</button><button aria-pressed={preferences.theme === "system"} className={preferences.theme === "system" ? "chosen" : ""} onClick={() => setPreference("theme", "system")}>System</button></div></div>
          <div className="settings-section"><h3>Campus profile</h3><label className="field-label">I am using NeoByte as a<select value={preferences.audience} onChange={(event) => setPreference("audience", event.target.value as AudienceRole | "")}><option value="">Choose a role</option><option value="applicant">Applicant</option><option value="parent">Parent or guardian</option><option value="student">Current student</option></select></label><p className="settings-note">This only changes the suggestions shown on your campus start page.</p></div>
          <div className="settings-section"><h3>Conversation</h3>
            <SettingToggle title="Voice conversation" subtitle="Speak a question and hear the answer" checked={preferences.voiceConversation} onChange={(value) => setPreference("voiceConversation", value)} />
            <SettingToggle title="Read responses aloud" subtitle="Automatically speak each new response" checked={preferences.autoPlay} onChange={(value) => setPreference("autoPlay", value)} />
            <SettingToggle title="Use server speech" subtitle="Generate the primary voice with Groq Orpheus" checked={preferences.ttsEnabled} onChange={(value) => setPreference("ttsEnabled", value)} />
            <SettingToggle title="Allow browser fallback" subtitle="Use a matching installed voice when server speech is unavailable" checked={preferences.browserFallback} onChange={(value) => setPreference("browserFallback", value)} />
          </div>
          <div className="settings-section"><h3>Browser voice</h3>
            {voices.length ? <label className="field-label">Voice<select value={preferences.browserVoice} onChange={(event) => setPreference("browserVoice", event.target.value)}><option value="">Choose a matching language automatically</option>{voices.map((voice) => <option key={browserVoiceKey(voice)} value={browserVoiceKey(voice)}>{voice.name} · {voice.lang}</option>)}</select></label> : <p className="settings-note">No browser voices are currently available. Server Orpheus speech supports English and Saudi Arabic.</p>}
            <p className="settings-note">Browser fallback is enabled by default so Listen keeps working if server speech is unavailable. NeoByte chooses a voice that matches the response language.</p>
            <label className="field-label speech-rate">Speech speed <span>{preferences.speechRate.toFixed(1)}×</span><input type="range" min="0.75" max="1.25" step="0.05" value={preferences.speechRate} onChange={(event) => setPreference("speechRate", Number(event.target.value))} /></label>
          </div>
          <div className="settings-section danger-section"><h3>Local history</h3><button className="text-action danger" onClick={clearCurrent} disabled={!current}>Delete current conversation</button><button className="text-action danger" onClick={clearAll} disabled={!conversations.length}>Clear all conversations in this browser</button><p className="settings-note">Conversation history is stored in this browser only. It does not contain backend credentials.</p></div>
          <div className="settings-footer">NeoByte · Preferences are saved on this device</div>
        </section>
      </div>}
    </div>
    </LazyMotion>
    </MotionConfig>
  );
}

function SettingToggle({ title, subtitle, checked, onChange }: { title: string; subtitle: string; checked: boolean; onChange: (value: boolean) => void }) {
  return <label className="setting-toggle"><span><strong>{title}</strong><small>{subtitle}</small></span><input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} /><span className="toggle-track" aria-hidden="true" /></label>;
}
