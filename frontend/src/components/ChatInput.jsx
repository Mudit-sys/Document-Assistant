import React, { useRef, useState, useEffect } from "react";
import { API_BASE } from "../config";

const ChatInput = ({
  searchMode,
  targetLanguage,
  input,
  setInput,
  handleKeyDown,
  toggleListening,
  isListening,
  handleSend,
  loading,
  uploading,
  setUploading,
  appendMessage,
  chatId,
  setSelectedPdfUrl,
}) => {
  const fileInputRef = useRef(null);
  const previewUrlRef = useRef(null);
  const [attachedFile, setAttachedFile] = useState(null);

  useEffect(
    () => () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    },
    [],
  );

  const handleFileSelection = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = URL.createObjectURL(file);
    setSelectedPdfUrl(previewUrlRef.current);
    setAttachedFile(file);
    e.target.value = "";
  };

  const removeAttachment = () => {
    setAttachedFile(null);
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setSelectedPdfUrl(null);
  };

  const handleSubmit = async () => {
    const uploadChatId = chatId;
    if (!attachedFile) {
      handleSend(input);
      return;
    }

    const file = attachedFile;
    const question = input.trim();
    let summaryForHistory = "";
    let uploadSucceeded = false;

    setUploading(true);
    appendMessage(uploadChatId, {
      role: "assistant",
      text: `⏳ Analyzing '${file.name}' into vector space...`,
    });

    const formData = new FormData();
    formData.append("file", file);
    formData.append("chat_id", uploadChatId);

    try {
      const res = await fetch(`${API_BASE}/api/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");

      summaryForHistory = `assistant: ${data.summary}\n`;
      appendMessage(uploadChatId, {
        role: "assistant",
        text: `✅ **Success!** I have ingested *${file.name}*.

**🤖 Executive Summary:**
${data.summary}

What questions do you have?`,
        pdfButton: true,
      });
      setAttachedFile(null);
      setInput("");
      uploadSucceeded = true;
    } catch (err) {
      appendMessage(uploadChatId, {
        role: "assistant",
        text: `⚠️ Error: ${err.message}`,
      });
    } finally {
      setUploading(false);
    }

    if (uploadSucceeded && question)
      await handleSend(question, summaryForHistory, uploadChatId);
  };

  const handleComposerKeyDown = (e) => {
    if (attachedFile && e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
      return;
    }
    handleKeyDown(e);
  };

  return (
    <div className="input-area">
      <input
        type="file"
        accept="application/pdf"
        ref={fileInputRef}
        style={{ display: "none" }}
        onChange={handleFileSelection}
      />

      <div className="composer-column">
        {attachedFile && (
          <div className="attachment-chip">
            <span className="attachment-type">PDF</span>
            <span className="attachment-name" title={attachedFile.name}>
              {attachedFile.name}
            </span>
            <button
              type="button"
              className="attachment-remove"
              onClick={removeAttachment}
              title="Remove attachment"
              aria-label="Remove attachment"
            >
              ×
            </button>
          </div>
        )}

        <div className="textarea-with-button">
          <textarea
            placeholder={
              searchMode === "web"
                ? "Ask an open-ended Internet Question..."
                : `Ask your AI directly in ${targetLanguage}...`
            }
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleComposerKeyDown}
            rows={1}
          />

          <button
            type="button"
            className="upload-pill-btn"
            onClick={() => fileInputRef.current?.click()}
            title="Attach PDF"
          >
            +
          </button>
        </div>
      </div>

      <button
        onClick={toggleListening}
        className={`mic-btn ${isListening ? "listening" : ""}`}
        title="Voice Dictation"
      >
        🎤
      </button>
      <button
        onClick={handleSubmit}
        disabled={(!input.trim() && !attachedFile) || loading || uploading}
        className="send-btn"
      >
        {loading || uploading ? "..." : "Send"}
      </button>
    </div>
  );
};

export default ChatInput;
