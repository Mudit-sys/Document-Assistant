import React, { useState, useRef, useEffect, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import { API_BASE } from "../config";
import Sidebar from "../components/Sidebar";
import DevPanel from "../components/DevPanel";
import ChatHeader from "../components/ChatHeader";
import MessageList from "../components/MessageList";
import ChatInput from "../components/ChatInput";
import PdfViewer from "../components/PdfViewer";

const Dashboard = ({ isAdmin }) => {
  const navigate = useNavigate();
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(1);
  const [messages, setMessages] = useState([]);
  const [account, setAccount] = useState(null);
  const [accountReady, setAccountReady] = useState(false);
  const [sessionsReady, setSessionsReady] = useState(false);
  const [sessionError, setSessionError] = useState("");

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [loadingSessionId, setLoadingSessionId] = useState(null);
  const [chatHistoryStr, setChatHistoryStr] = useState("");

  const [uploading, setUploading] = useState(false);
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
    model: "Llama 3.1",
  });
  const [showDevPanel, setShowDevPanel] = useState(false);

  const imageInputRef = useRef(null);
  const [animatedMessageIds, setAnimatedMessageIds] = useState(() => new Set());
  const activeSessionIdRef = useRef(activeSessionId);
  activeSessionIdRef.current = activeSessionId;

  useEffect(() => {
    let isCurrent = true;
    fetch(`${API_BASE}/api/auth/me`, { credentials: "include" })
      .then((response) => response.json())
      .then((data) => {
        if (isCurrent) setAccount(data.user);
      })
      .catch(() => {})
      .finally(() => {
        if (isCurrent) setAccountReady(true);
      });
    return () => {
      isCurrent = false;
    };
  }, []);

  const createSession = useCallback(
    async (
      name = "New Chat",
      greeting = "Ready! Upload a new PDF or talk to the Agent.",
    ) => {
      const initialMessages = [{ role: "assistant", text: greeting }];
      let session = {
        id: globalThis.crypto.randomUUID(),
        name,
        messages: initialMessages,
      };

      if (account) {
        const response = await fetch(`${API_BASE}/api/chats`, {
          method: "POST",
          credentials: "include",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name, messages: initialMessages }),
        });
        const data = await response.json();
        if (!response.ok)
          throw new Error(data.detail || "Could not create chat.");
        session = data;
      }

      setSessions((previous) => [session, ...previous]);
      setActiveSessionId(session.id);
      setMessages(session.messages);
      return session;
    },
    [account],
  );

  const deleteSession = async (sessionId) => {
    if (account) {
      const response = await fetch(`${API_BASE}/api/chats/${sessionId}`, {
        method: "DELETE",
        credentials: "include",
      });
      if (response.status === 401) {
        navigate("/login?mode=login");
        return;
      }
      if (!response.ok) throw new Error("Could not delete this chat.");
    }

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
    if (!accountReady) return undefined;
    let isCurrent = true;

    const loadSessions = async () => {
      setSessionsReady(false);
      setSessionError("");
      let initialSessions;

      if (account) {
        const response = await fetch(`${API_BASE}/api/chats`, {
          credentials: "include",
        });
        if (response.status === 401) {
          navigate("/login?mode=login");
          return;
        }
        const data = await response.json();
        if (!response.ok)
          throw new Error(data.detail || "Could not load chats.");
        initialSessions = data.sessions;
        const accountGreeting = `Welcome back, ${account.username}. How can I help you today?`;
        initialSessions = initialSessions.map((session) => ({
          ...session,
          messages: session.messages.map((message) =>
            message.text === "Welcome Guest. How can I help you today?"
              ? { ...message, text: accountGreeting }
              : message,
          ),
        }));
      } else {
        const key = isAdmin ? "rag_admin_sessions" : "rag_guest_sessions";
        const saved = localStorage.getItem(key);
        initialSessions = saved ? JSON.parse(saved) : [];
      }

      if (!isCurrent) return;
      if (!initialSessions.length) {
        const greeting = account
          ? `Welcome back, ${account.username}. How can I help you today?`
          : isAdmin
            ? "Welcome back, Admin. All systems are online."
            : "Welcome Guest. How can I help you today?";
        await createSession("First Chat", greeting);
      } else {
        setSessions(initialSessions);
        setActiveSessionId(initialSessions[0].id);
        setMessages(initialSessions[0].messages);
      }
      if (isCurrent) setSessionsReady(true);
    };

    loadSessions().catch((error) => {
      if (isCurrent) {
        setSessionError(error.message || "Could not load your chats.");
        setSessionsReady(true);
      }
    });

    return () => {
      isCurrent = false;
    };
  }, [account, accountReady, createSession, isAdmin, navigate]);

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
    let history = "";
    messages.forEach((message) => {
      history += `${message.role}: ${message.text}\n`;
    });
    setChatHistoryStr(history);
  }, [messages]);

  useEffect(() => {
    if (!sessionsReady || sessions.length === 0) return;
    if (!account) {
      const key = isAdmin ? "rag_admin_sessions" : "rag_guest_sessions";
      localStorage.setItem(key, JSON.stringify(sessions));
      return;
    }

    const activeSession = sessions.find(
      (session) => session.id === activeSessionId,
    );
    if (!activeSession) return;
    fetch(`${API_BASE}/api/chats/${activeSession.id}`, {
      method: "PUT",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: activeSession.name,
        messages: activeSession.messages,
      }),
    })
      .then((response) => {
        if (response.status === 401) navigate("/login?mode=login");
      })
      .catch(() => {});
  }, [account, activeSessionId, isAdmin, navigate, sessions, sessionsReady]);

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
    let logText = `📚 Document Chat Log (${sessions.find((s) => s.id === activeSessionId)?.name})\n===============================\n\n`;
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

  const extractLinkFromText = (text) => {
    if (!text) return null;
    const match = text.match(/(?:https?:\/\/|www\.)[^\s<>"']+/i);
    if (!match) return null;
    return match[0].replace(/[.,;!?]+$/, "");
  };

  const handleSend = async (overrideText = null, historyAppend = "") => {
    const rawText = overrideText || input.trim();
    if (!rawText) return;

    const detectedLink = extractLinkFromText(rawText);
    if (detectedLink) {
      const remainingText = rawText
        .replace(detectedLink, "")
        .replace(/\s+/g, " ")
        .trim();

      const requestSessionId = activeSessionId;
      let ingestionSucceeded = false;
      setLoading(true);
      setLoadingSessionId(requestSessionId);
      setUploading(true);

      try {
        const formData = new FormData();
        formData.append("link", detectedLink);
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
          text: `✅ I ingested the website and added it to the AI brain: ${detectedLink}`,
        };
        setSessions((prev) =>
          prev.map((session) =>
            session.id === requestSessionId
              ? { ...session, messages: [...session.messages, successMessage] }
              : session,
          ),
        );
        if (activeSessionIdRef.current === requestSessionId) {
          setMessages((prev) => [...prev, successMessage]);
        }
      } catch (err) {
        const errorMessage = {
          id: globalThis.crypto.randomUUID(),
          role: "assistant",
          text: `⚠️ URL ingestion failed: ${err.message}`,
        };
        setSessions((prev) =>
          prev.map((session) =>
            session.id === requestSessionId
              ? { ...session, messages: [...session.messages, errorMessage] }
              : session,
          ),
        );
        if (activeSessionIdRef.current === requestSessionId) {
          setMessages((prev) => [...prev, errorMessage]);
        }
      } finally {
        setLoading(false);
        setLoadingSessionId(null);
        setUploading(false);
        if (!overrideText) setInput("");
      }

      if (ingestionSucceeded && remainingText) {
        return handleSend(remainingText, historyAppend);
      }
      return;
    }

    const userMsg = rawText;

    const requestSessionId = activeSessionId;
    const userMessage = {
      id: globalThis.crypto.randomUUID(),
      role: "user",
      text: userMsg,
    };
    setMessages((prev) => [...prev, userMessage]);
    setSessions((prev) =>
      prev.map((session) =>
        session.id === requestSessionId
          ? { ...session, messages: [...session.messages, userMessage] }
          : session,
      ),
    );
    if (!overrideText) setInput("");
    setLoading(true);
    setLoadingSessionId(requestSessionId);

    if (messages.length === 1) {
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
          chat_history: `${chatHistoryStr}${historyAppend}`,
          language: targetLanguage,
          search_mode: searchMode,
          mode: mode,
          allow_web_fallback: allowWebFallback,
        }),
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
      setSessions((prev) =>
        prev.map((session) =>
          session.id === requestSessionId
            ? {
                ...session,
                messages: [...session.messages, assistantMessage],
              }
            : session,
        ),
      );
      if (activeSessionIdRef.current === requestSessionId) {
        setMessages((prev) => [...prev, assistantMessage]);
      }
    } catch (err) {
      const errorMessage = {
        id: globalThis.crypto.randomUUID(),
        role: "assistant",
        text: `⚠️ API Error: ${err.message}`,
      };
      setSessions((prev) =>
        prev.map((session) =>
          session.id === requestSessionId
            ? { ...session, messages: [...session.messages, errorMessage] }
            : session,
        ),
      );
      if (activeSessionIdRef.current === requestSessionId) {
        setMessages((prev) => [...prev, errorMessage]);
      }
    } finally {
      setLoading(false);
      setLoadingSessionId(null);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  if (!sessionsReady) return null;
  if (sessionError) {
    return <main className="auth-page">{sessionError}</main>;
  }
  if (sessions.length === 0) return null;

  return (
    <div className={`app-container ${isPdfOpen ? "split-view" : ""}`}>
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
        account={account}
        setAccount={setAccount}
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
          setMessages={setMessages}
          setLoading={setLoading}
          setLoadingSessionId={setLoadingSessionId}
          activeSessionId={activeSessionId}
          imageInputRef={imageInputRef}
          uploading={uploading}
          loading={loading}
          setIsPdfOpen={setIsPdfOpen}
          setSessions={setSessions}
          setSelectedPdfUrl={setSelectedPdfUrl}
          isAdmin={isAdmin}
          createSession={createSession}
          account={account}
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
          loading={loading}
          uploading={uploading}
          setUploading={setUploading}
          setMessages={setMessages}
          setSelectedPdfUrl={setSelectedPdfUrl}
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
