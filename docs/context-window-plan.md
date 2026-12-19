# Context Window Management Plan

## 1. Context Meter Implementation

### Overview
The context meter visualizes per-chat token usage relative to the model's context window limit. It provides real-time feedback on token consumption across different components of the chat pipeline.

### Token Counting Strategy
**Preferred Method**: Provider token usage from LangChain AIMessage metadata
- LangChain ChatGroq calls return `usage_metadata`/`response_metadata` with provider token counts
- Extract from: `AIMessage.response_metadata.get("token_usage", {})` for each LLM call
- Fields typically include: `prompt_tokens`, `completion_tokens`, `total_tokens`
- Aggregate across all pipeline calls (retrieval, generation, reranking if applicable)

**Fallback Method**: Estimator without per-render tokenizer
- Pre-computed token-to-character ratios per model (configured in backend)
- Character-based estimation: `estimated_tokens = chars * ratio`
- Ratios determined from sample data and provider documentation
- Cached estimation avoids running tokenizer on every UI render

### Configuration
Add `MODEL_CONTEXT_WINDOW` to `app/config.py` as environment-overridable dict:
```python
# app/config.py
MODEL_CONTEXT_WINDOW = {
    "openai/gpt-oss-20b": 16384,  # Default GROQ_MODEL, verify against provider docs
    # Add other supported models as needed
    "__default__": 16384,
}
```

**Frontend model limit source**: Backend config endpoint or response metadata
- No hardcoded model limits in frontend components
- Obtain selected model's limit via: `/api/config` endpoint or in chat response
- Current configured model: `config.GROQ_MODEL` (default: `openai/gpt-oss-20b`)

### Backend API Enhancement
Extend the response format to include context usage metadata derived from LangChain metadata:
```python
# PipelineResult extensions in app/pipelines/base.py
class PipelineResult(TypedDict):
    answer: str
    citations: list[Citation]
    trace: list[TraceEntry]
    latency_ms: int
    usage: dict  # Current: {"llm_calls": int, "retries": int}
    # Proposed addition nested under usage.context

# In API response (app/api/ask.py):
{
  "answer": "...",
  "sources": [...],
  "usage": {
    # Current fields preserved
    "llm_calls": 1,
    "retries": 0,
    # Optional provider token totals
    "prompt_tokens": 512,
    "completion_tokens": 47,
    "total_tokens": 559,
    
    # Required nested context breakdown
    "context": {
      "system_prompt": 512,      # Estimated system prompt tokens
      "history": 1205,           # Combined chat history tokens
      "retrieved": 3250,         # Retrieved document chunks tokens
      "question": 47,            # Current query tokens
      "total": 5014,             # Sum of all components
      "limit": 16384,            # From MODEL_CONTEXT_WINDOW[GROQ_MODEL]
      "percentage": 30.6         # (total / limit) * 100
    }
  }
}
```

**Token usage collection**: Generate breakdown from pipeline components:
```python
# Construct context breakdown 
context_usage = {
    "system_prompt": estimate_system_tokens(),  # Based on template + model
    "history": estimate_chat_history_tokens(chat_history),
    "retrieved": estimate_retrieved_tokens(retrieved_docs),
    "question": estimate_question_tokens(question),
    "total": total_estimated_tokens,
    "limit": MODEL_CONTEXT_WINDOW[GROQ_MODEL],
    "percentage": (total_estimated_tokens / limit) * 100
}

**Estimator fallback**: Character-based estimation for breakdown components:
```python
# Precomputed token-to-character ratios per model
TOKEN_RATIOS = {
    "openai/gpt-oss-20b": 0.25,  # ~4 chars per token, verify against provider docs
}

def estimate_component_tokens(text: str, model: str) -> int:
    ratio = TOKEN_RATIOS.get(model, TOKEN_RATIOS["__default__"])
    return int(len(text) * ratio)
```

Each component estimated separately for breakdown accuracy.

### Frontend Component
Create a `ContextMeter` React component with the following features:

**Visual Elements**:
- Progress bar showing usage percentage from backend `usage.context.percentage`
- Color coding: green (<70%), yellow (70-90%), red (>90%)
- Tooltip with exact token counts from `usage.context` fields
- Warning indicators near limit (e.g., 85%+)

**UI Integration**:
- Primary location: Dashboard sidebar/DevPanel expansion
- Show model limit from backend: `Model: openai/gpt-oss-20b (16K context)`
- Compact view option for chat header area

**Empty/Unknown States**:
- "Context usage unavailable" when no token usage data
- Disabled state during loading/estimation
- Fallback to character count display if token count unavailable

**Component Props**:
```jsx
<ContextMeter
  usage={lastMeta?.usage}  // Contains llm_calls, retries, and context breakdown
  currentModel={metrics.model}
  isLoading={loading}
/>
```

**Component implementation**:
```jsx
// Access nested context data
const contextUsage = props.usage?.context;
const percentage = contextUsage?.percentage || 0;
const totalTokens = contextUsage?.total || 0;
const limitTokens = contextUsage?.limit || 16384;
const breakdown = {
  system_prompt: contextUsage?.system_prompt || 0,
  history: contextUsage?.history || 0,
  retrieved: contextUsage?.retrieved || 0,
  question: contextUsage?.question || 0
};
```

## 2. Conversation Compaction

### Threshold-Based Trigger
**Default threshold**: 75% of context window (character count based on `MAX_CHAT_HISTORY_CHARS`)
**Configurable**: Via user settings (50-90% range)
**Manual trigger**: Explicit "Compact" button in UI - confirms before action

### Compaction as Explicit Action
**Process flow**:
1. User clicks "Compact" button or threshold warning appears
2. Frontend calls backend compaction endpoint with current session messages
3. Backend returns summary plus metadata
4. Frontend stores returned `kind: "summary"` message in session
5. Subsequent `buildChatHistory` uses summary plus recent messages

**No async compaction in `buildChatHistory`**: Function remains pure/synchronous
```javascript
// Current function stays unchanged - no async API calls
export function buildChatHistory(
  messages,
  historyAppend = "",
  limit = MAX_CHAT_HISTORY_CHARS,
) {
  // Logic unchanged - processes messages array as-is
  // Summary messages (kind: "summary") are regular messages in the array
}
```

### Summary Message Structure
```javascript
{
  id: "summary_<timestamp>",
  role: "system",
  kind: "summary",
  text: "Summary of previous conversation: ...",
  metadata: {
    original_turn_count: 8,
    preserved_turn_count: 3,
    summarized_turns: [1, 2, 3, 4, 5],
    dropped_citations: ["citation_1", "citation_2"],
    timestamp: "2024-01-15T10:30:00Z"
  }
}
```

**Rendering order**: Summary messages appear chronologically where they replace messages
- User sees summary at appropriate position in chat timeline
- Recent messages appear after summary

### Citation Preservation Strategy
**Citations in summaries**: Explicitly marked as "summarized citations"
**Dropped citations**: Listed in metadata for transparency
**Critical citations**: Option to preserve by keeping source message intact

### Backend Compaction Endpoint
```python
POST /api/chat/compact
{
  "messages": [...],           # Original message array
  "model": "openai/gpt-oss-20b",
  "preserve_last_n": 3,        # Recent turns to keep verbatim
  "max_summary_tokens": 500    # Target summary length
}

Response:
{
  "compacted_messages": [...],  # Summary message + preserved recent messages
  "summary_text": "...",        # Generated summary text
  "token_savings": 2150,        # Estimated tokens saved
  "dropped_citations": [...],   # Citations lost in summarization
  "metadata": {...}            # For summary message metadata
}
```

### Subsequent Chat API Contract
All chat requests (`POST /api/ask`) must accept:
```python
{
  "mode": "naive|advanced|agentic",
  "question": "...",
  "chat_history": "..."  # Current: built from recent messages
  "chat_summary": "..."  # New: compacted summary text (if exists)
}
```

**Pipeline consumption**:
- `chat_summary` provides older conversation context
- `chat_history` provides recent verbatim messages
- Combined in prompt template: `{chat_summary}\n\nRecent conversation:\n{chat_history}`

### Mode-Specific Behavior
**Naive mode**: Treats summary as historical context (no special handling)
**Advanced mode**: Can reference summary with appropriate caveats
**Agentic mode**: Request-scoped graph; no persistent memory update needed

**Important**: Agentic graph is request-scoped without persistent memory
- Summary included in current request context
- No need to update persistent agent state

### Failure/Rollback Behavior
- **Failed summarization**: Return error, session unchanged
- **Poor quality summary**: User option to delete summary message
- **Citation loss**: Warning dialog lists dropped citations
- **State preservation**: Original messages remain in session backup

### Testing Strategy
**Unit tests**:
- Summary message integrity
- Citation preservation logic
- BuildChatHistory with summary messages

**API tests**:
- Compaction endpoint error handling
- Chat API with `chat_summary` parameter
- Backward compatibility (missing `chat_summary`)

**UI/Integration tests**:
- Compact button workflow
- Summary message rendering
- Citation preservation warnings

**Effort Estimate**: Medium (2-3 weeks)
- Backend compaction API: 3-4 days
- Summary pipeline: 2-3 days
- Frontend components: 2-3 days
- Testing & polish: 2-3 days

## 3. Compatibility with Phase 5.5

### Centralized History Building
The existing `buildChatHistory` function in `frontend/src/utils/chatHistory.js` must remain pure and synchronous.

**Integration approach**: Summary messages are regular messages in the session array
```javascript
// No changes to buildChatHistory function
// Summary messages (kind: "summary") are processed like other messages
// The function builds history from whatever messages are in the array

// Compaction workflow:
// 1. User clicks Compact button
// 2. Call POST /api/chat/compact
// 3. Receive compacted_messages array
// 4. Replace session messages with compacted_messages
// 5. buildChatHistory uses new array automatically
```

### Document Scoping Independence
**Critical**: Per-chat document scoping remains independent of history compaction
- Retrieved document chunks: Determined by current query + similarity search (Phase 5.5)
- Document selection: Unaffected by conversation history compression
- **Summaries are NOT retrieved/grounding evidence**: Must be clearly distinguished from source documents

**Summary distinction**:
- Summaries are generative content, not retrieved context
- Citations in summaries require explicit disclaimers
- Model prompts must distinguish between summary context and retrieved evidence

## Constraints and Considerations

### Model-Specific Token Counting
- Tokens are model-specific (different tokenizers)
- Provider billing tokens may differ from context window estimation
- Character-based estimation less accurate but avoids runtime tokenizer overhead

### LangChain Token Usage Capture
- Dependent on LangChain provider implementation
- `ChatGroq` may expose `response_metadata["token_usage"]`
- Fallback to character estimation when metadata unavailable

### Retrieved Context Variability
- Document chunks vary per request based on similarity scoring (Phase 5.5)
- Token count fluctuates with retrieval results
- Context meter shows post-request actuals, not pre-request forecasts

### Summary Integrity
**Critical constraint**: Summaries must not be silently treated as grounded source evidence
- Summaries are generative content, not source documents
- Must be visually distinguished from retrieved context in UI
- Model prompts must explicitly separate summary context from retrieved evidence
- Citations in summaries require explicit disclaimers

### Performance Implications
- Token counting adds minimal backend computation
- No tokenizer calls on frontend renders
- Compaction API calls only on explicit user action

### Privacy and Data Retention
- Original messages persist in session backup for reversion
- User consent required for automated summarization (manual trigger)
- Summary retention aligns with existing session data policies

---

## Implementation Outline

### Phase 1: Foundation (Week 1)
1. Backend `MODEL_CONTEXT_WINDOW` config in `app/config.py`
2. LangChain token usage extraction from `response_metadata`
3. Character-to-token ratio estimation fallback

### Phase 2: Context Meter (Week 2)
1. Backend API extension for token counts in `usage` field
2. `ContextMeter` React component
3. DevPanel integration with model limit display
4. Empty/loading states

### Phase 3: Compaction Core (Week 3)
1. Backend `/api/chat/compact` endpoint
2. Summary message generation pipeline
3. Citation preservation/drop tracking
4. Chat API enhancement for `chat_summary` parameter

### Phase 4: Integration (Week 4)
1. Frontend Compact button with confirmation
2. Summary message storage in sessions
3. `buildChatHistory` compatibility (no changes needed)
4. Revert/delete summary functionality

### Phase 5: Polish & Testing (Week 5)
1. Comprehensive test suite
2. Performance validation
3. Edge case handling
4. User documentation

---

**Word Count**: ~1800 words

**Next Steps**:
1. Review and refine this plan with stakeholders
2. Begin Phase 1 implementation with configuration system
3. Establish baseline token counting accuracy