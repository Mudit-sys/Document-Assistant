import React, { useEffect, useRef, useState } from "react";
import TypewriterMessage from "./TypewriterMessage";
import TracePanel from "./TracePanel";

const MessageList = ({
  messages,
  loading,
  handleSpeak,
  handleSend,
  setIsPdfOpen,
  activeSessionId,
  animatedMessageIds,
  onMessageAnimationStart,
  onMessageAnimationComplete,
}) => {
  const containerRef = useRef(null);
  const shouldFollowLatestRef = useRef(true);
  const [showJumpToBottom, setShowJumpToBottom] = useState(false);

  useEffect(() => {
    const container = containerRef.current;
    if (container && shouldFollowLatestRef.current) {
      container.scrollTo({ top: container.scrollHeight, behavior: "smooth" });
    }
  }, [messages, loading]);

  const handleScroll = () => {
    const container = containerRef.current;
    if (!container) return;
    const isAtBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight < 4;
    shouldFollowLatestRef.current = isAtBottom;
    setShowJumpToBottom(!isAtBottom);
  };

  const handleWheel = (event) => {
    const container = containerRef.current;
    if (event.deltaY < 0 && container?.scrollTop > 0) {
      shouldFollowLatestRef.current = false;
      setShowJumpToBottom(true);
    }
  };

  const jumpToBottom = () => {
    shouldFollowLatestRef.current = true;
    setShowJumpToBottom(false);
    containerRef.current?.scrollTo({
      top: containerRef.current.scrollHeight,
      behavior: "smooth",
    });
  };

  return (
    <div className="messages-shell">
      <div
        ref={containerRef}
        className="messages-container"
        onScroll={handleScroll}
        onWheel={handleWheel}
      >
        {messages.map((msg, i) => (
          <div
            key={`${activeSessionId}-${msg.id || i}`}
            className={`message-wrapper ${msg.role === "user" ? "align-right" : "align-left"}`}
          >
            <div className={`message-bubble ${msg.role}`}>
              {msg.role === "assistant" ? (
                <TypewriterMessage
                  msgObj={msg}
                  animate={Boolean(
                    msg.animate &&
                    !msg.animationPlayed &&
                    !animatedMessageIds.has(msg.id),
                  )}
                  followLatestRef={shouldFollowLatestRef}
                  onAnimationStart={() => onMessageAnimationStart(msg.id)}
                  onAnimationComplete={() => onMessageAnimationComplete(msg.id)}
                />
              ) : (
                <>
                  {msg.image && (
                    <img
                      src={msg.image}
                      alt="Upload"
                      style={{
                        maxWidth: "100%",
                        borderRadius: "10px",
                        display: "block",
                        marginBottom: "10px",
                      }}
                    />
                  )}
                  <p style={{ whiteSpace: "pre-wrap" }}>{msg.text}</p>
                </>
              )}

              {msg.role === "assistant" &&
                (!msg.animate || msg.animationPlayed) &&
                msg.trace?.length > 0 && (
                  <TracePanel trace={msg.trace} mode={msg.mode} />
                )}

              {msg.role === "assistant" &&
                (!msg.animate || msg.animationPlayed) &&
                (msg.usage?.unverified || msg.usage?.grounded === false) && (
                  <div className="unverified-warning">
                    ⚠️ This answer could not be fully verified against the
                    sources.
                  </div>
                )}

              {msg.pdfButton && (
                <button
                  className="action-btn"
                  style={{
                    marginTop: "15px",
                    background: "rgba(16, 185, 129, 0.2)",
                    color: "#10b981",
                    border: "1px solid rgba(16, 185, 129, 0.5)",
                    borderRadius: "8px",
                    padding: "5px 10px",
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    gap: "5px",
                  }}
                  onClick={() => setIsPdfOpen(true)}
                >
                  📄 View Uploaded PDF
                </button>
              )}

              {msg.role === "assistant" && (
                <div className="ai-buttons">
                  <button
                    className="voice-btn"
                    onClick={() => handleSpeak(msg.text)}
                  >
                    🔊 Translate & Speak
                  </button>
                </div>
              )}

              {msg.suggestions && msg.suggestions.length > 0 && (
                <div className="suggestion-chips">
                  <p className="chip-title">✨ Predictive Follow-Ups:</p>
                  {msg.suggestions.map((sug, idx) => (
                    <button
                      key={idx}
                      className="chip-option"
                      onClick={() => handleSend(sug)}
                    >
                      {sug}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div className="message-wrapper align-left">
            <div className="message-bubble assistant loading-indicator">
              <span className="dot"></span>
              <span className="dot"></span>
              <span className="dot"></span>
            </div>
          </div>
        )}
      </div>
      {showJumpToBottom && (
        <button
          className="jump-to-bottom"
          type="button"
          onClick={jumpToBottom}
          title="Jump to bottom"
        >
          ↓ Jump to bottom
        </button>
      )}
    </div>
  );
};

export default MessageList;
