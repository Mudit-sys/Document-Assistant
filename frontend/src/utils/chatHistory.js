export const MAX_CHAT_HISTORY_CHARS = 50000;

/**
 * Build chat history from the most recent messages without exceeding the
 * backend's character budget. Whole messages are preferred; a single
 * oversized newest message is truncated rather than dropped.
 */
export function buildChatHistory(
  messages,
  historyAppend = "",
  limit = MAX_CHAT_HISTORY_CHARS,
) {
  let history = "";
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i];
    const line = `${message.role}: ${message.text}\n`;
    if (history.length + line.length > limit) {
      if (!history) history = line.slice(-limit);
      break;
    }
    history = line + history;
  }

  const combined = `${history}${historyAppend || ""}`;
  return combined.length > limit
    ? combined.slice(combined.length - limit)
    : combined;
}