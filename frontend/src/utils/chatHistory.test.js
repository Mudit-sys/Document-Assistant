import test from "node:test";
import assert from "node:assert/strict";
import {
  appendMessageToSession,
  buildChatHistory,
  clearStoredSessions,
  getSessionMessages,
  mergeSessionStores,
} from "./chatHistory.js";

const sessions = [
  {
    id: "a",
    messages: [
      { role: "user", text: "Question from chat A" },
      { role: "assistant", text: "Answer from chat A" },
    ],
  },
  {
    id: "b",
    messages: [
      { role: "user", text: "Question from chat B" },
      { role: "assistant", text: "Answer from chat B" },
    ],
  },
  {
    id: "new",
    messages: [{ role: "assistant", text: "Ready! Upload a PDF." }],
  },
];

test("chat A history contains only chat A messages", () => {
  const originalLength = sessions[0].messages.length;
  const history = buildChatHistory(getSessionMessages(sessions, "a"));

  assert.match(history, /chat A/);
  assert.doesNotMatch(history, /chat B/);
  assert.equal(sessions[0].messages.length, originalLength);
});

test("chat B history contains only chat B messages", () => {
  const history = buildChatHistory(getSessionMessages(sessions, "b"));

  assert.match(history, /chat B/);
  assert.doesNotMatch(history, /chat A/);
});

test("a new chat with only a greeting has no other chat messages", () => {
  const history = buildChatHistory(getSessionMessages(sessions, "new"));

  assert.match(history, /Ready! Upload a PDF\./);
  assert.doesNotMatch(history, /chat A/);
  assert.doesNotMatch(history, /chat B/);
});

test("history stays within the character limit", () => {
  const longSessions = [
    {
      id: "long",
      messages: Array.from({ length: 50 }, (_, index) => ({
        role: index % 2 === 0 ? "user" : "assistant",
        text: `Message number ${index} with some extra content.`,
      })),
    },
  ];

  const limit = 120;
  const history = buildChatHistory(
    getSessionMessages(longSessions, "long"),
    "",
    limit,
  );

  assert.ok(history.length <= limit, `expected <= ${limit}, got ${history.length}`);
});

test("getSessionMessages returns an empty array for an unknown session", () => {
  assert.deepEqual(getSessionMessages(sessions, "missing"), []);
});

test("mergeSessionStores keeps sessions from both stores when ids are disjoint", () => {
  const guest = [
    { id: "guest-only", messages: [{ role: "user", text: "Guest" }] },
  ];
  const legacy = [
    { id: "legacy-only", messages: [{ role: "user", text: "Legacy" }] },
  ];

  const merged = mergeSessionStores(guest, legacy);

  assert.deepEqual(
    merged.map((session) => session.id),
    ["guest-only", "legacy-only"],
  );
  assert.equal(merged[0], guest[0]);
  assert.equal(merged[1], legacy[0]);
  assert.equal(guest.length, 1);
  assert.equal(legacy.length, 1);
});

test("mergeSessionStores keeps the duplicate with more messages, preferring legacy on ties", () => {
  const guest = [
    { id: "dup", messages: [{ role: "user", text: "short" }] },
    { id: "tie", messages: [{ role: "user", text: "guest tie" }] },
  ];
  const legacy = [
    {
      id: "dup",
      messages: [
        { role: "user", text: "legacy one" },
        { role: "assistant", text: "legacy two" },
      ],
    },
    { id: "tie", messages: [{ role: "assistant", text: "legacy tie" }] },
  ];

  const merged = mergeSessionStores(guest, legacy);
  const duplicate = merged.find((session) => session.id === "dup");
  const tie = merged.find((session) => session.id === "tie");

  assert.equal(merged.length, 2);
  assert.equal(duplicate.messages.length, 2);
  assert.equal(duplicate.messages[1].text, "legacy two");
  assert.equal(tie.messages[0].text, "legacy tie");
});

test("mergeSessionStores returns an empty array for malformed input without throwing", () => {
  assert.doesNotThrow(() => mergeSessionStores("{not json", null));
  assert.doesNotThrow(() => mergeSessionStores(undefined, "garbage"));
  assert.deepEqual(mergeSessionStores("{not json", null), []);
  assert.deepEqual(mergeSessionStores(undefined, "garbage"), []);
  assert.deepEqual(mergeSessionStores(42, { foo: "bar" }), []);
});

test("appendMessageToSession adds only to the target session without mutating the source", () => {
  const source = [
    { id: "a", messages: [{ role: "user", text: "A question" }] },
    { id: "b", messages: [{ role: "user", text: "B question" }] },
  ];
  const message = { role: "assistant", text: "A answer" };
  const updated = appendMessageToSession(source, "a", message);

  assert.notEqual(updated, source);
  assert.equal(updated.length, 2);
  assert.equal(updated[0].messages.length, 2);
  assert.equal(updated[0].messages[1], message);
  assert.equal(updated[1], source[1]);
  assert.equal(source[0].messages.length, 1);
  assert.equal(source[1].messages.length, 1);
});

test("clearStoredSessions removes both session keys and leaves unrelated keys untouched", () => {
  const store = new Map([
    ["rag_guest_sessions", "[]"],
    ["rag_chat_sessions", "[]"],
    ["unrelated_key", "keep me"],
  ]);
  const removed = [];
  const fakeStorage = {
    removeItem(key) {
      removed.push(key);
      store.delete(key);
    },
  };

  clearStoredSessions(fakeStorage);

  assert.equal(removed.length, 2);
  assert.ok(removed.includes("rag_guest_sessions"));
  assert.ok(removed.includes("rag_chat_sessions"));
  assert.equal(store.has("rag_guest_sessions"), false);
  assert.equal(store.has("rag_chat_sessions"), false);
  assert.equal(store.get("unrelated_key"), "keep me");
});

test("buildChatHistory after switching sessions only includes the target session", () => {
  const store = [
    { id: "first", messages: [{ role: "user", text: "Only first chat" }] },
    { id: "second", messages: [{ role: "user", text: "Only second chat" }] },
  ];

  const firstHistory = buildChatHistory(getSessionMessages(store, "first"));
  assert.match(firstHistory, /Only first chat/);
  assert.doesNotMatch(firstHistory, /Only second chat/);

  const updated = appendMessageToSession(store, "first", {
    role: "assistant",
    text: "First follow up",
  });
  const secondHistory = buildChatHistory(
    getSessionMessages(updated, "second"),
  );
  assert.match(secondHistory, /Only second chat/);
  assert.doesNotMatch(secondHistory, /Only first chat/);
  assert.doesNotMatch(secondHistory, /First follow up/);
});
