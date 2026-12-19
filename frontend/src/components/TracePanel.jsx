import React, { useState } from "react";

const TracePanel = ({ trace, mode }) => {
  const [open, setOpen] = useState(false);
  if (!Array.isArray(trace) || trace.length === 0) return null;

  const label = mode === "agentic" ? "Agent steps" : "Retrieval steps";

  return (
    <div className="trace-panel">
      <button
        type="button"
        className="trace-toggle"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
      >
        {open ? "▾" : "▸"} {label} ({trace.length})
      </button>
      {open && (
        <ol className="trace-list">
          {trace.map((step, index) => (
            <li key={`${step.step}-${index}`} className="trace-item">
              <div className="trace-item-header">
                <strong>{step.step}</strong>
                {step.decision ? <span> — {step.decision}</span> : null}
                {typeof step.latency_ms === "number" ? (
                  <span className="trace-latency"> · {step.latency_ms} ms</span>
                ) : null}
              </div>
              {step.detail && Object.keys(step.detail).length > 0 && (
                <pre className="trace-detail">
                  {JSON.stringify(step.detail, null, 2)}
                </pre>
              )}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
};

export default TracePanel;
