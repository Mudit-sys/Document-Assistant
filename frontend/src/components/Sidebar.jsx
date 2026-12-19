import React, { useState } from "react";

const Sidebar = ({
  sessions,
  activeSessionId,
  setActiveSessionId,
  setMessages,
  createSession,
  deleteSession,
  showDevPanel,
  setShowDevPanel,
  targetLanguage,
  setTargetLanguage,
  exportLog,
}) => {
  const [showSettings, setShowSettings] = useState(false);

  return (
    <aside className="chat-history-sidebar glass-panel">
      <button
        className="new-chat-btn"
        onClick={() =>
          createSession().catch((error) => window.alert(error.message))
        }
      >
        ➕ New Chat
      </button>
      <p className="sidebar-title">Recent Threads</p>
      <div className="sessions-list">
        {sessions.map((s) => (
          <div
            key={s.id}
            className={`session-item ${s.id === activeSessionId ? "active" : ""}`}
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
            }}
            onClick={() => {
              setActiveSessionId(s.id);
              setMessages(s.messages);
            }}
          >
            <span
              style={{
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              💬 {s.name}
            </span>
            <span
              onClick={(e) => {
                e.stopPropagation();
                deleteSession(s.id).catch((error) =>
                  window.alert(error.message),
                );
              }}
              style={{
                color: "rgba(239, 68, 68, 0.8)",
                cursor: "pointer",
                padding: "0 5px",
              }}
              title="Delete Chat"
            >
              🗑️
            </span>
          </div>
        ))}
      </div>
      <div
        className="sidebar-footer"
        style={{ display: "flex", flexDirection: "column", gap: "10px" }}
      >
        <button
          className="action-btn"
          onClick={() => setShowSettings(!showSettings)}
          style={{
            width: "100%",
            justifyContent: "center",
            marginBottom: showSettings ? "0" : "10px",
          }}
        >
          ⚙️ Settings {showSettings ? "▲" : "▼"}
        </button>

        {showSettings && (
          <div
            style={{
              background: "var(--bg-primary)",
              padding: "10px",
              borderRadius: "8px",
              border: "1px solid var(--border-color)",
              marginBottom: "10px",
              display: "flex",
              flexDirection: "column",
              gap: "10px",
            }}
          >
            <button
              className="dev-toggle-btn"
              onClick={() => setShowDevPanel(!showDevPanel)}
              style={{ width: "100%" }}
            >
              {showDevPanel ? "Close Analytics" : "⚙️ Diagnostics"}
            </button>
            <select
              className="lang-select"
              value={targetLanguage}
              onChange={(e) => setTargetLanguage(e.target.value)}
              style={{ width: "100%" }}
            >
              <option value="English">🇺🇸 English</option>
              <option value="Spanish">🇪🇸 Español</option>
              <option value="French">🇫🇷 Français</option>
              <option value="Hindi">🇮🇳 Hindi</option>
            </select>
            <button
              className="action-btn"
              onClick={exportLog}
              style={{ width: "100%" }}
            >
              📥 Export Log
            </button>
          </div>
        )}

        <p style={{ textAlign: "center" }}>Powered by FAISS RAG</p>
      </div>
    </aside>
  );
};

export default Sidebar;
