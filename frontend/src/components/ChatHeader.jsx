import React from "react";
import { API_BASE } from "../config";
import { clearStoredSessions } from "../utils/chatHistory";
import { AlertTriangle } from "lucide-react";

const ChatHeader = ({
  searchMode,
  setSearchMode,
  mode,
  setMode,
  allowWebFallback,
  setAllowWebFallback,
  setIsPdfOpen,
  setSessions,
  setSelectedPdfUrl,
  createSession,
}) => {
  const resetDashboard = async () => {
    if (
      !window.confirm(
        "WARNING: This deletes all indexed documents (including the bundled research corpus) and all local chats. Continue?",
      )
    )
      return;
    try {
      const res = await fetch(`${API_BASE}/api/wipe`, { method: "POST" });
      if (!res.ok) {
        alert(
          "Backend Server error: You MUST restart your Python terminal server (Ctrl+C then python -m app.main) to enable the Wipe feature!",
        );
        return;
      }
    } catch {
      alert("Network Error: Make sure your Python backend server is running.");
      return;
    }

    clearStoredSessions(localStorage);
    setSessions([]);
    try {
      await createSession("New Session", "Memory Professionally wiped! Ready.");
    } catch (error) {
      alert(error.message || "Could not create a new chat session.");
    }
    setSelectedPdfUrl(null);
    setIsPdfOpen(false);
  };

  return (
    <header className="chat-header">
      <h1>Document Assistant</h1>

      <div className="action-bar header-tools">
        <select
          className="lang-select"
          value={searchMode === "web" ? "web" : mode}
          onChange={(e) => {
            const value = e.target.value;
            if (value === "web") {
              setSearchMode("web");
            } else {
              setSearchMode("pdf");
              setMode(value);
            }
          }}
        >
          <option value="naive">Naive RAG</option>
          <option value="advanced">Advanced RAG</option>
          <option value="agentic">Agentic RAG</option>
          <option value="web">Explicit Internet Search</option>
        </select>
        {searchMode !== "web" && mode === "agentic" && (
          <label className="fallback-toggle">
            <input
              type="checkbox"
              checked={allowWebFallback}
              onChange={(e) => setAllowWebFallback(e.target.checked)}
            />
            Web fallback
          </label>
        )}
      </div>

      <div className="action-bar">
        <button className="action-btn danger-btn" onClick={resetDashboard}>
          <AlertTriangle className="icon" /> Wipe All
        </button>
      </div>
    </header>
  );
};

export default ChatHeader;
