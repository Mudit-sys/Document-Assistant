import React from "react";
import { API_BASE } from "../config";
import { clearStoredSessions } from "../utils/chatHistory";
import {
  Brain,
  Video,
  Camera,
  Globe,
  Zap,
  BrainCircuit,
  Bot,
  AlertTriangle,
  Upload,
  Eye
} from "lucide-react";

const ChatHeader = ({
  searchMode,
  setSearchMode,
  mode,
  setMode,
  allowWebFallback,
  setAllowWebFallback,
  setUploading,
  appendMessage,
  setLoading,
  setLoadingSessionId,
  activeSessionId,
  imageInputRef,
  uploading,
  loading,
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

  const ingestYouTube = async () => {
    const targetChatId = activeSessionId;
    const link = prompt(
      "Enter a standard YouTube URL (e.g. https://www.youtube.com/watch?v=...) to ingest its transcript into the AI FAISS Brain:",
    );
    if (!link) return;

    setUploading(true);
    appendMessage(targetChatId, {
      role: "assistant",
      text: `Scraping mathematical transcript from YouTube Video and generating vector clusters...`,
    });

    try {
      const formData = new FormData();
      formData.append("link", link);
      formData.append("chat_id", targetChatId);
      const res = await fetch(`${API_BASE}/api/youtube`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail);

      appendMessage(targetChatId, {
        role: "assistant",
        text: `Successfully multi-mapped YouTube Video into FAISS Vector Space! You can now cross-reference it with the PDFs.`,
      });
    } catch (err) {
      appendMessage(targetChatId, {
        role: "assistant",
        text: `Error during YouTube Ingestion: ${err.message}`,
      });
    } finally {
      setUploading(false);
    }
  };

  const handleImageUpload = async (e) => {
    const targetChatId = activeSessionId;
    const file = e.target.files[0];
    if (!file) return;

    const imgUrl = URL.createObjectURL(file);
    appendMessage(targetChatId, {
      role: "user",
      text: "Please analyze this complex chart/diagram in extreme detail.",
      image: imgUrl,
    });
    setLoading(true);
    setLoadingSessionId(targetChatId);

    const formData = new FormData();
    formData.append("image", file);
    try {
      const res = await fetch(`${API_BASE}/api/vision`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Vision inference failed.");

      appendMessage(targetChatId, {
        role: "assistant",
        text: `**Vision Protocol Analysis:**\n\n${data.answer}`,
      });
    } catch (err) {
      appendMessage(targetChatId, {
        role: "assistant",
        text: `Vision Error: ${err.message}`,
      });
    } finally {
      setLoading(false);
      setLoadingSessionId(null);
      if (imageInputRef.current) imageInputRef.current.value = null;
    }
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

        <button
          className="action-btn"
          style={{ color: "#f87171" }}
          onClick={ingestYouTube}
          disabled={uploading}
        >
          {uploading ? (
            <>
              <Upload className="icon" /> Uploading...
            </>
          ) : (
            <>
              <Video className="icon" /> YouTube
            </>
          )}
        </button>
        <input
          type="file"
          accept="image/*"
          ref={imageInputRef}
          style={{ display: "none" }}
          onChange={handleImageUpload}
        />
        <button
          className="action-btn"
          style={{ color: "#c084fc" }}
          onClick={() => imageInputRef.current?.click()}
          disabled={uploading || loading}
        >
          {loading ? (
            <>
              <Upload className="icon" /> Uploading...
            </>
          ) : (
            <>
              <Camera className="icon" /> Analyze Chart
            </>
          )}
        </button>
      </div>
    </header>
  );
};

export default ChatHeader;
