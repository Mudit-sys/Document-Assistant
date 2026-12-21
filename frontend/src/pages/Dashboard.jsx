import React, { useState, useRef, useEffect, useCallback } from "react";
import { API_BASE } from "../config";
import Sidebar from "../components/Sidebar";
import DevPanel from "../components/DevPanel";
import ChatHeader from "../components/ChatHeader";
import MessageList from "../components/MessageList";
import ChatInput from "../components/ChatInput";
import PdfViewer from "../components/PdfViewer";
import {
  appendMessageToSession as appendSessionMessage,
  buildChatHistory,
  getSessionMessages,
  mergeSessionStores,
} from "../utils/chatHistory";

const SESSIONS_KEY = "rag_guest_sessions";
const LEGACY_SESSIONS_KEY = "rag_chat_sessions";

const parseStoredSessions = (raw) => {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
};

// T2 briefly stored guest history under LEGACY_SESSIONS_KEY. Merge both stores
// once so returning users keep every chat, keeping guest data primary. Only
// retire the legacy key after the merged store is safely written.
const loadStoredSessions = () => {
  let guestRaw = null;
  let legacyRaw = null;
  try {
    guestRaw = localStorage.getItem(SESSIONS_KEY);
    legacyRaw = localStorage.getItem(LEGACY_SESSIONS_KEY);
  } catch {
    return [];
  }

  const merged = mergeSessionStores(
    parseStoredSessions(guestRaw),
    parseStoredSessions(legacyRaw),
  );

  if (legacyRaw) {
    try {
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(merged));
      localStorage.removeItem(LEGACY_SESSIONS_KEY);
    } catch {
      // Keep legacy data intact if either storage operation fails.
    }
  }

  return merged;
};

const Dashboard = () => {
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(1);
  const [messages, setMessages] = useState([]);
  const [sessionsReady, setSessionsReady] = useState(false);

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [loadingSessionId, setLoadingSessionId] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [chatLoading, setChatLoading] = useState(false); // Separate state for cancellable chat requests
  const [selectedPdfUrl, setSelectedPdfUrl] = useState(null);
  const [isPdfOpen, setIsPdfOpen] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;

  const [targetLanguage, setTargetLanguage] = useState("English");
  const [searchMode, setSearchMode] = useState("pdf");
  const [mode, setMode] = useState("naive");
  const [allowWebFallback, setAllowWebFallback] = useState(true);

  const [metrics, setMetrics] = useState({
    uptime: 0,
    vectors: 0,
    pdfs: 0,
    model: "loading...",
  });
  const [showDevPanel, setShowDevPanel] = useState(false);

  // Theme state
  const [theme, setTheme] = useState(() => {
    const savedTheme = localStorage.getItem("theme");
    if (savedTheme === "light" || savedTheme === "dark") {
      return savedTheme;
    }
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  });
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  const imageInputRef = useRef(null);
  const [animatedMessageIds, setAnimatedMessageIds] = useState(() => new Set());
  const activeSessionIdRef = useRef(activeSessionId);
  activeSessionIdRef.current = activeSessionId;
  const sessionsRef = useRef(sessions);
  sessionsRef.current = sessions;
  const abortControllerRef = useRef(null);
  // Theme toggle function
  const toggleTheme = () => {
    const newTheme = theme === "light" ? "dark" : "light";
    setTheme(newTheme);
    localStorage.setItem("theme", newTheme);
  };

  // Apply theme to document
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const appendMessageToSession = useCallback((sessionId, message) => {
    setSessions((previous) =>
      appendSessionMessage(previous, sessionId, message),
    );
    if (activeSessionIdRef.current === sessionId) {
      setMessages((previous) => [...previous, message]);
    }
  }, []);

  const createSession = useCallback(
    async (
      name = "New Chat",
      greeting = "Ready! Upload a new PDF or talk to the Agent.",
    ) => {
      const session = {
        id: globalThis.crypto.randomUUID(),
        name,
        messages: [{ role: "assistant", text: greeting }],
      };

      setSessions((previous) => [session, ...previous]);
      setActiveSessionId(session.id);
      setMessages(session.messages);
      return session;
    },
    [],
  );

  const deleteSession = async (sessionId) => {
    const remainingSessions = sessions.filter(
      (session) => session.id !== sessionId,
    );
    if (remainingSessions.length === 0) {
      setSessions([]);
      await createSession("New Session");
      return;
    }

    setSessions(remainingSessions);
    if (activeSessionId === sessionId) {
      setActiveSessionId(remainingSessions[0].id);
      setMessages(remainingSessions[0].messages);
    }
  };

  useEffect(() => {
    let isCurrent = true;

    const loadSessions = async () => {
      setSessionsReady(false);
      const initialSessions = loadStoredSessions();

      if (!isCurrent) return;
      if (!initialSessions.length) {
        await createSession(
          "First Chat",
          "Welcome Guest. How can I help you today?",
        );
      } else {
        setSessions(initialSessions);
        setActiveSessionId(initialSessions[0].id);
        setMessages(initialSessions[0].messages);
      }
      if (isCurrent) setSessionsReady(true);
    };

    loadSessions().catch(() => {
      if (isCurrent) setSessionsReady(true);
    });

    return () => {
      isCurrent = false;
    };
  }, [createSession]);

  useEffect(() => {
    if (!sessionsReady || messages.length === 0) return;
    setSessions((prev) => {
      const activeId = activeSessionIdRef.current;
      return prev.map((session) =>
        session.id === activeId ? { ...session, messages } : session,
      );
    });
  }, [messages, sessionsReady]);

  useEffect(() => {
    if (!sessionsReady || sessions.length === 0) return;
    try {
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
    } catch {
      // Storage may be full or blocked; keep in-memory sessions working.
    }
  }, [sessions, sessionsReady]);

  useEffect(() => {
    const pollMetrics = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/metrics`);
        const data = await res.json();
        if (res.ok) setMetrics(data);
      } catch {
        // Metrics polling is best-effort; ignore transient failures.
      }
    };
    pollMetrics();
    const interval = setInterval(pollMetrics, 5000);
    return () => clearInterval(interval);
  }, []);

  const handleSpeak = (text) => {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const msg = new SpeechSynthesisUtterance();
      msg.text = text.replace(/[*#]/g, "");
      if (targetLanguage === "Spanish") msg.lang = "es-ES";
      if (targetLanguage === "French") msg.lang = "fr-FR";
      if (targetLanguage === "Hindi") msg.lang = "hi-IN";

      window.speechSynthesis.speak(msg);
    }
  };

  const toggleListening = () => {
    if (!SpeechRecognition)
      return alert("Microphone unsupported in this browser.");
    const recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    if (targetLanguage === "Spanish") recognition.lang = "es-ES";
    if (targetLanguage === "French") recognition.lang = "fr-FR";

    recognition.onstart = () => setIsListening(true);
    recognition.onresult = (e) => {
      const transcript = e.results[0][0].transcript;
      setInput((prev) => prev + (prev.endsWith(" ") ? "" : " ") + transcript);
    };
    recognition.onerror = () => setIsListening(false);
    recognition.onend = () => setIsListening(false);
    recognition.start();
  };

  const exportLog = () => {
    let logText = `Document Chat Log (${sessions.find((s) => s.id === activeSessionId)?.name})\n===============================\n\n`;
    messages.forEach((m) => {
      logText += `[${m.role.toUpperCase()}]:\n${m.text}\n\n--------------------\n`;
    });
    const blob = new Blob([logText], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "Document_Chat_Log.txt";
    a.click();
    URL.revokeObjectURL(url);
  };

  const markMessageAnimationStart = (messageId) => {
    if (!messageId) return;
    setAnimatedMessageIds((previous) => {
      if (previous.has(messageId)) return previous;
      return new Set(previous).add(messageId);
    });
    setMessages((previous) =>
      previous.map((message) =>
        message.id === messageId
          ? { ...message, animationPlayed: true }
          : message,
      ),
    );
  };

  const markMessageAnimationComplete = (messageId) => {
    if (!messageId) return;
    setMessages((previous) =>
      previous.map((message) =>
        message.id === messageId
          ? { ...message, animate: false, animationPlayed: true }
          : message,
      ),
    );
  };

  const abortCurrentRequest = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setLoading(false);
    setLoadingSessionId(null);
    setChatLoading(false);
  };

  const extractLinkFromText = (text) => {
    if (!text) return null;
    const match = text.match(/(?:https?:\/\/|www\.)[^\s<>"']+/i);
    if (!match) return null;
    return match[0].replace(/[.,;!?]+$/, "");
  };

  const handleSend = async (
    overrideText = null,
    historyAppend = "",
    sessionId = null,
  ) => {
    const rawText = overrideText || input.trim();
    if (!rawText) return;

    // Prevent multiple requests while any request/ingestion is active
    if (loading || chatLoading || uploading) {
      return;
    }

    // Abort any ongoing request before starting a new one
    abortCurrentRequest();

    const requestSessionId = sessionId || activeSessionIdRef.current;
    const sessionMessages = getSessionMessages(
      sessionsRef.current,
      requestSessionId,
    );

    const detectedLink = extractLinkFromText(rawText);
    if (detectedLink) {
      const remainingText = rawText
        .replace(detectedLink, "")
        .replace(/\s+/g, " ")
        .trim();

      let ingestionSucceeded = false;
      setLoading(true);
      setLoadingSessionId(requestSessionId);
      setUploading(true);

      try {
        const formData = new FormData();
        formData.append("link", detectedLink);
        formData.append("chat_id", requestSessionId);
        const res = await fetch(`${API_BASE}/api/scrape`, {
          method: "POST",
          body: formData,
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Could not ingest the URL.");
        ingestionSucceeded = true;

        const successMessage = {
          id: globalThis.crypto.randomUUID(),
          role: "assistant",
          text: `I ingested the website and added it to the AI brain: ${detectedLink}`,
        };
        appendMessageToSession(requestSessionId, successMessage);
      } catch (err) {
        const errorMessage = {
          id: globalThis.crypto.randomUUID(),
          role: "assistant",
          text: `URL ingestion failed: ${err.message}`,
        };
        appendMessageToSession(requestSessionId, errorMessage);
      } finally {
        setLoading(false);
        setLoadingSessionId(null);
        setUploading(false);
        if (!overrideText) setInput("");
      }

      if (ingestionSucceeded && remainingText) {
        return handleSend(remainingText, historyAppend, requestSessionId);
      }
      return;
    }

    const userMsg = rawText;

    const userMessage = {
      id: globalThis.crypto.randomUUID(),
      role: "user",
      text: userMsg,
    };
    appendMessageToSession(requestSessionId, userMessage);
    if (!overrideText) setInput("");

    // Set all loading states for this chat request
    setLoading(true);
    setLoadingSessionId(requestSessionId);
    setChatLoading(true);

    // Create request-local AbortController
    const controller = new AbortController();
    abortControllerRef.current = controller;

    if (sessionMessages.length === 1) {
      fetch(`${API_BASE}/api/title`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: userMsg }),
      })
        .then((r) => r.json())
        .then((data) => {
          setSessions((prev) =>
            prev.map((s) =>
              s.id === requestSessionId ? { ...s, name: data.title } : s,
            ),
          );
        })
        .catch(() => {});
    }

    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: userMsg,
          chat_history: buildChatHistory(sessionMessages, historyAppend),
          chat_id: requestSessionId,
          language: targetLanguage,
          search_mode: searchMode,
          mode: mode,
          allow_web_fallback: allowWebFallback,
        }),
        signal: controller.signal,
      });

      const data = await res.json();
      if (!res.ok)
        throw new Error(
          data.detail || "Our backend server rejected the query.",
        );

      const assistantMessage = {
        id: globalThis.crypto.randomUUID(),
        role: "assistant",
        text: data.answer,
        sources: data.sources,
        citations: data.citations,
        suggestions: data.suggestions,
        trace: data.trace,
        latency_ms: data.latency_ms,
        usage: data.usage,
        mode: data.mode,
        animate: true,
        animationPlayed: false,
      };
      appendMessageToSession(requestSessionId, assistantMessage);
    } catch (err) {
      // Don't show error message for aborted requests
      if (err.name !== "AbortError") {
        const errorMessage = {
          id: globalThis.crypto.randomUUID(),
          role: "assistant",
          text: `API Error: ${err.message}`,
        };
        appendMessageToSession(requestSessionId, errorMessage);
      }
    } finally {
      // Always reset chatLoading for this specific request
      setChatLoading(false);

      // Only reset state and clear abortControllerRef if this is still the active request
      if (abortControllerRef.current === controller) {
        setLoading(false);
        setLoadingSessionId(null);
        abortControllerRef.current = null;
      }
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  if (!sessionsReady) return null;
  if (sessions.length === 0) return null;

  return (
    <div className={`app-container ${isPdfOpen ? "split-view" : ""} ${isSidebarOpen ? "sidebar-open" : ""}`}>
      <div className="blob blob-1"></div>
      <div className="blob blob-2"></div>

      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        setActiveSessionId={setActiveSessionId}
        setMessages={setMessages}
        createSession={createSession}
        deleteSession={deleteSession}
        showDevPanel={showDevPanel}
        setShowDevPanel={setShowDevPanel}
        targetLanguage={targetLanguage}
        setTargetLanguage={setTargetLanguage}
        exportLog={exportLog}
        isSidebarOpen={isSidebarOpen}
        setIsSidebarOpen={setIsSidebarOpen}
        theme={theme}
        toggleTheme={toggleTheme}
      />

      <DevPanel
        showDevPanel={showDevPanel}
        metrics={metrics}
        mode={searchMode === "web" ? "web" : mode}
        lastMeta={messages.filter((m) => m.role === "assistant").slice(-1)[0]}
      />

      <main className="glass-panel main-chat">
        <ChatHeader
          searchMode={searchMode}
          setSearchMode={setSearchMode}
          mode={mode}
          setMode={setMode}
          allowWebFallback={allowWebFallback}
          setAllowWebFallback={setAllowWebFallback}
          setUploading={setUploading}
          appendMessage={appendMessageToSession}
          setLoading={setLoading}
          setLoadingSessionId={setLoadingSessionId}
          activeSessionId={activeSessionId}
          imageInputRef={imageInputRef}
          uploading={uploading}
          loading={loading}
          setIsPdfOpen={setIsPdfOpen}
          setSessions={setSessions}
          setSelectedPdfUrl={setSelectedPdfUrl}
          createSession={createSession}
        />

        <MessageList
          messages={messages}
          loading={loading && loadingSessionId === activeSessionId}
          handleSpeak={handleSpeak}
          handleSend={handleSend}
          setIsPdfOpen={setIsPdfOpen}
          activeSessionId={activeSessionId}
          animatedMessageIds={animatedMessageIds}
          onMessageAnimationStart={markMessageAnimationStart}
          onMessageAnimationComplete={markMessageAnimationComplete}
        />

        <ChatInput
          searchMode={searchMode}
          targetLanguage={targetLanguage}
          input={input}
          setInput={setInput}
          handleKeyDown={handleKeyDown}
          toggleListening={toggleListening}
          isListening={isListening}
          handleSend={handleSend}
          chatLoading={chatLoading}
          loading={loading}
          uploading={uploading}
          setUploading={setUploading}
          appendMessage={appendMessageToSession}
          chatId={activeSessionId}
          setSelectedPdfUrl={setSelectedPdfUrl}
          abortCurrentRequest={abortCurrentRequest}
        />
      </main>

      {isPdfOpen && selectedPdfUrl && (
        <PdfViewer
          selectedPdfUrl={selectedPdfUrl}
          setIsPdfOpen={setIsPdfOpen}
        />
      )}
    </div>
  );
};

export default Dashboard;
