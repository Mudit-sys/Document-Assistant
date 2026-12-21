import React, { useState, useRef, useEffect, useCallback } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Square, FileText } from "lucide-react";

const remarkBrToBreak = () => (tree) => {
  const convertBreaks = (node) => {
    if (!node.children) return;

    node.children = node.children.flatMap((child) => {
      if (child.type !== "html" || !/<br\s*\/?\s*>/i.test(child.value)) {
        convertBreaks(child);
        return [child];
      }

      return child.value.split(/(<br\s*\/?\s*>)/gi).flatMap((part) => {
        if (/^<br\s*\/?\s*>$/i.test(part)) return [{ type: "break" }];
        return part ? [{ type: "html", value: part }] : [];
      });
    });
  };

  convertBreaks(tree);
};

const markdownPlugins = [remarkGfm, remarkBrToBreak];

const TypewriterMessage = ({
  msgObj,
  animate,
  followLatestRef,
  onAnimationStart,
  onAnimationComplete,
}) => {
  const [displayedText, setDisplayedText] = useState(() =>
    animate ? "" : msgObj.text,
  );
  const [isStopped, setIsStopped] = useState(false);
  const typeRef = useRef(null);
  const animateOnMountRef = useRef(animate);
  const animationStartNotifiedRef = useRef(false);
  const onAnimationStartRef = useRef(onAnimationStart);
  const onAnimationCompleteRef = useRef(onAnimationComplete);

  useEffect(() => {
    onAnimationStartRef.current = onAnimationStart;
    onAnimationCompleteRef.current = onAnimationComplete;
  }, [onAnimationStart, onAnimationComplete]);

  const scrollIfNeeded = useCallback(() => {
    const container = typeRef.current?.closest(".messages-container");
    if (!container || !followLatestRef?.current) return;
    container.scrollTo({ top: container.scrollHeight, behavior: "auto" });
  }, [followLatestRef]);

  useEffect(() => {
    if (!animateOnMountRef.current) {
      setDisplayedText(msgObj.text);
      return;
    }
    if (isStopped) return;

    if (!animationStartNotifiedRef.current) {
      animationStartNotifiedRef.current = true;
      onAnimationStartRef.current?.();
    }
    let currentText = "";
    let i = 0;

    const interval = setInterval(() => {
      if (i < msgObj.text.length) {
        currentText += msgObj.text.charAt(i);
        setDisplayedText(currentText);
        scrollIfNeeded();
        i++;
      } else {
        clearInterval(interval);
        scrollIfNeeded();
        onAnimationCompleteRef.current?.(msgObj.id);
      }
    }, 6);
    return () => clearInterval(interval);
  }, [isStopped, msgObj.id, msgObj.text, scrollIfNeeded]);

  const isDone = displayedText.length === msgObj.text.length || isStopped;
  return (
    <div ref={typeRef} className="markdown-content">
      <ReactMarkdown remarkPlugins={markdownPlugins}>
        {displayedText}
      </ReactMarkdown>
      {displayedText.length < msgObj.text.length && !isStopped && (
        <span className="typing-cursor">█</span>
      )}

      {!isDone && (
        <button
          onClick={() => {
            setIsStopped(true);
            setDisplayedText(msgObj.text);
            onAnimationCompleteRef.current?.(msgObj.id);
          }}
          style={{
            marginTop: "10px",
            background: "rgba(255,255,255,0.05)",
            border: "1px solid rgba(255,255,255,0.2)",
            color: "var(--text-secondary)",
            borderRadius: "10px",
            padding: "4px 12px",
            fontSize: "0.75rem",
            cursor: "pointer",
            transition: "all 0.2s",
            display: "flex",
            alignItems: "center",
            gap: "6px",
          }}
          onMouseOver={(e) => {
            e.target.style.color = "white";
            e.target.style.background = "rgba(255,255,255,0.1)";
          }}
          onMouseOut={(e) => {
            e.target.style.color = "var(--text-secondary)";
            e.target.style.background = "rgba(255,255,255,0.05)";
          }}
        >
          <Square className="icon-sm" /> Stop Generation
        </button>
      )}

      {isDone &&
        (msgObj.citations?.length > 0 || msgObj.sources?.length > 0) && (
          <details className="citation-box" style={{ marginTop: "15px" }}>
            <summary><FileText className="icon" style={{ marginRight: "8px", verticalAlign: "middle" }} /> View Source Citations</summary>
            <div className="citation-content">
              {msgObj.citations?.length > 0
                ? msgObj.citations.map((c, idx) => (
                    <div key={`${c.chunk_id || "c"}-${idx}`} className="source-item">
                      <strong>
                        Source {idx + 1}: {c.source_file} (Page {c.page})
                      </strong>
                      {c.chunk_id && (
                        <span className="chunk-id">
                          {" "}
                          · {c.chunk_id.slice(0, 16)}
                        </span>
                      )}
                      <p className="source-snippet">"{c.excerpt}"</p>
                    </div>
                  ))
                : msgObj.sources.map((s, idx) => (
                    <div key={idx} className="source-item">
                      <strong>
                        Source {idx + 1}: {s.source_file} (Page {s.page})
                      </strong>
                      <p className="source-snippet">"{s.page_content}"</p>
                    </div>
                  ))}
            </div>
          </details>
        )}
    </div>
  );
};

export default TypewriterMessage;
