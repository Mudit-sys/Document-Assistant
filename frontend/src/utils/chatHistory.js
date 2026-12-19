export const MAX_CHAT_HISTORY_CHARS = 50000;

const GUEST_SESSIONS_KEY = "rag_guest_sessions";
const LEGACY_SESSIONS_KEY = "rag_chat_sessions";

/**
 * Remove both the current and legacy guest-session stores so wiped chats
 * cannot be resurrected on the next load. Best-effort per key.
 */
export function clearStoredSessions(storage) {
  if (!storage || typeof storage.removeItem !== "function") return;

  for (const key of [GUEST_SESSIONS_KEY, LEGACY_SESSIONS_KEY]) {
    try {
      storage.removeItem(key);
    } catch {
      // Continue clearing the other key if one removal fails.
    }
  }
}

/**
 * Return a session's messages without mutating the sessions collection.
 * Unknown sessions fall back to an empty history.
 */
export function getSessionMessages(sessions, sessionId) {
  const session = sessions?.find((entry) => entry.id === sessionId);
  return session?.messages ?? [];
}

/**
 * Merge two session stores by id without dropping any session. Guest data is
 * primary (kept first); for duplicate ids the version with more messages wins,
 * with ties preferring the legacy entry.
 */
export function mergeSessionStores(guestSessions, legacySessions) {
  const guest = Array.isArray(guestSessions) ? guestSessions : [];
  const legacy = Array.isArray(legacySessions) ? legacySessions : [];
  const merged = guest.slice();
  const indexById = new Map();

  merged.forEach((session, index) => {
    if (session && session.id !== undefined) indexById.set(session.id, index);
  });

  legacy.forEach((session) => {
    if (!session || session.id === undefined) return;

    const index = indexById.get(session.id);
    if (index === undefined) {
      indexById.set(session.id, merged.length);
      merged.push(session);
      return;
    }

    const existing = merged[index];
    const existingCount = Array.isArray(existing.messages)
      ? existing.messages.length
      : 0;
    const candidateCount = Array.isArray(session.messages)
      ? session.messages.length
      : 0;

    if (candidateCount >= existingCount) merged[index] = session;
  });

  return merged;
}

/**
 * Return a new sessions array with `message` appended to the matching session.
 * The input array and its session objects are never mutated.
 */
export function appendMessageToSession(sessions, sessionId, message) {
  if (!Array.isArray(sessions)) return [];

  return sessions.map((session) =>
    session.id === sessionId
      ? { ...session, messages: [...(session.messages ?? []), message] }
      : session,
  );
}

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