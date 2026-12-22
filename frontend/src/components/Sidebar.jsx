import React, { useState } from "react";
import {
  Plus,
  MessageSquare,
  Trash2,
  Settings,
  ChevronUp,
  ChevronDown,
  Download,
  X,
  Menu
} from "lucide-react";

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
  isSidebarOpen,
  setIsSidebarOpen,
  theme,
  toggleTheme,
  llmConfig,
  llmProvider,
  llmModel,
  llmStatus,
  onLlmProviderChange,
  onLlmModelChange
}) => {
  const [showSettings, setShowSettings] = useState(false);

  const selectedLlmProvider = llmConfig?.providers?.find(
    (provider) => provider.id === llmProvider,
  );

  // Close sidebar on backdrop click and Escape key
  const handleBackdropClick = (e) => {
    if (e.target.classList.contains('sidebar-backdrop')) {
      setIsSidebarOpen(false);
    }
  };

  // Add Escape key listener
  React.useEffect(() => {
    const handleEscape = (e) => {
      if (e.key === 'Escape' && isSidebarOpen) {
        setIsSidebarOpen(false);
      }
    };
    window.addEventListener('keydown', handleEscape);
    return () => window.removeEventListener('keydown', handleEscape);
  }, [isSidebarOpen, setIsSidebarOpen]);

  return (
    <>
      {!isSidebarOpen && (
        <button
          className="mobile-menu-button"
          onClick={() => setIsSidebarOpen(true)}
          aria-label="Menu"
        >
          <Menu className="icon" />
        </button>
      )}
      {isSidebarOpen && (
        <div
          className="sidebar-backdrop"
          onClick={handleBackdropClick}
        />
      )}
      <aside className={`chat-history-sidebar ${isSidebarOpen ? "open" : ""}`}>
        <div className="sidebar-header">
          <h2 className="brand-title">Document Assistant</h2>
          <div style={{ display: "flex", gap: "8px" }}>
            <button
              className="theme-toggle"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
            >
              {theme === "light" ? (
                <svg className="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
                </svg>
              ) : (
                <svg className="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="5" />
                  <line x1="12" y1="1" x2="12" y2="3" />
                  <line x1="12" y1="21" x2="12" y2="23" />
                  <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
                  <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
                  <line x1="1" y1="12" x2="3" y2="12" />
                  <line x1="21" y1="12" x2="23" y2="12" />
                  <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
                  <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
                </svg>
              )}
            </button>
            <button
              className="sidebar-close-btn"
              onClick={() => setIsSidebarOpen(false)}
              aria-label="Close sidebar"
            >
              <X className="icon" />
            </button>
          </div>
        </div>
        <button
          className="new-chat-btn"
          onClick={() =>
            createSession().catch((error) => window.alert(error.message))
          }
          aria-label="New Chat"
        >
          <Plus className="icon" /> New Chat
        </button>
        <p className="sidebar-title">Recent Threads</p>
        <div className="sessions-list">
          {sessions.map((s) => (
            <div
              key={s.id}
              className={`session-item ${s.id === activeSessionId ? "active" : ""}`}
              onClick={() => {
                setActiveSessionId(s.id);
                setMessages(s.messages);
                setIsSidebarOpen(false);
              }}
            >
              <MessageSquare className="icon" style={{ marginRight: "8px", flexShrink: 0 }} />
              <span
                style={{
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                  flex: 1,
                }}
              >
                {s.name}
              </span>
              <button
                className="delete-session-btn"
                onClick={(e) => {
                  e.stopPropagation();
                  deleteSession(s.id).catch((error) =>
                    window.alert(error.message),
                  );
                }}
                aria-label="Delete Chat"
              >
                <Trash2 className="icon-sm" />
              </button>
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
            <Settings className="icon" /> Settings {showSettings ? <ChevronUp className="icon" /> : <ChevronDown className="icon" />}
          </button>

          {showSettings && (
            <div
              style={{
                background: "var(--bg-primary)",
                padding: "12px",
                borderRadius: "var(--radius-md)",
                border: "1px solid var(--border-color)",
                marginBottom: "10px",
                display: "flex",
                flexDirection: "column",
                gap: "12px",
              }}
            >
              <button
                className="dev-toggle-btn"
                onClick={() => setShowDevPanel(!showDevPanel)}
                style={{ width: "100%", display: "flex", alignItems: "center", gap: "8px", justifyContent: "center" }}
              >
                {showDevPanel ? (
                  <>
                    <X className="icon" /> Close Analytics
                  </>
                ) : (
                  <>
                    <Settings className="icon" /> Diagnostics
                  </>
                )}
              </button>
              <div className="llm-settings">
                <label className="llm-setting">
                  <span>LLM provider</span>
                  <select
                    className="lang-select"
                    aria-label="LLM provider"
                    value={llmProvider}
                    onChange={(event) => onLlmProviderChange(event.target.value)}
                    disabled={!llmConfig}
                  >
                    {!llmConfig && <option value="">Unavailable</option>}
                    {llmConfig?.providers?.map((provider) => (
                      <option
                        key={provider.id}
                        value={provider.id}
                        disabled={!provider.configured}
                      >
                        {provider.label}
                        {!provider.configured ? " (API key required)" : ""}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="llm-setting">
                  <span>LLM model</span>
                  <select
                    className="lang-select"
                    aria-label="LLM model"
                    value={llmModel}
                    onChange={(event) => onLlmModelChange(event.target.value)}
                    disabled={!llmConfig || !selectedLlmProvider?.configured}
                  >
                    {!llmConfig && <option value="">Unavailable</option>}
                    {selectedLlmProvider?.models?.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.label}
                      </option>
                    ))}
                  </select>
                </label>
                <p
                  className={`llm-status ${llmStatus?.type || "idle"}`}
                  role="status"
                >
                  {llmStatus?.message || "LLM settings unavailable."}
                </p>
              </div>
              <select
                className="lang-select"
                value={targetLanguage}
                onChange={(e) => setTargetLanguage(e.target.value)}
                style={{ width: "100%" }}
              >
                <option value="English">English</option>
                <option value="Spanish">Español</option>
                <option value="French">Français</option>
                <option value="Hindi">Hindi</option>
              </select>
              <button
                className="action-btn"
                onClick={exportLog}
                style={{ width: "100%", display: "flex", alignItems: "center", gap: "8px", justifyContent: "center" }}
              >
                <Download className="icon" /> Export Log
              </button>
            </div>
          )}

          <p style={{ textAlign: "center" }}>Powered by FAISS RAG</p>
        </div>
      </aside>
    </>
  );
};

export default Sidebar;
