"""Chat scope validation and visibility helpers.

Rules:
- Missing ``chat_id`` metadata key: unknown legacy -> False
- ``chat_id`` is None or "" -> global chunk -> True
- ``chat_id`` is the reserved legacy sentinel -> always False
- Non-empty normal ``chat_id`` must exactly match the requester -> True
- Otherwise -> False
"""

LEGACY_CHAT_ID = "__legacy__"
MAX_CHAT_ID_LENGTH = 100


def normalize_chat_id(chat_id: str) -> str:
    """Validate and canonicalize a chat ID for storage/querying.

    Requires a non-blank string, strips surrounding whitespace, rejects the
    reserved legacy sentinel and whitespace/control characters inside IDs.
    """
    if not isinstance(chat_id, str):
        raise ValueError("chat_id must be a non-blank string.")
    normalized = chat_id.strip()
    if not normalized:
        raise ValueError(
            "chat_id must be non-blank and non-whitespace-only."
        )
    if normalized == LEGACY_CHAT_ID:
        raise ValueError(
            f"chat_id '{LEGACY_CHAT_ID}' is reserved and cannot be used."
        )
    if len(normalized) > MAX_CHAT_ID_LENGTH:
        raise ValueError(
            f"chat_id must be at most {MAX_CHAT_ID_LENGTH} characters."
        )
    if any(char.isspace() or not char.isprintable() for char in normalized):
        raise ValueError(
            "chat_id must not contain whitespace or control characters."
        )
    return normalized


def normalize_optional_chat_id(chat_id: str | None) -> str | None:
    """Normalize an optional chat_id: None stays None, otherwise normalize.
    
    Returns None if chat_id is None, otherwise returns normalize_chat_id(chat_id).
    Invalid chat_id raises ValueError.
    """
    if chat_id is None:
        return None
    return normalize_chat_id(chat_id)


def is_chunk_visible(metadata: dict, chat_id: str | None) -> bool:
    """Return True if the chunk should be visible to the given chat."""
    metadata = metadata or {}
    if "chat_id" not in metadata:
        return False

    chunk_chat_id = metadata["chat_id"]

    # Quarantined legacy records are never visible, even to the sentinel ID.
    if chunk_chat_id == LEGACY_CHAT_ID:
        return False

    # Global chunk: visible to all.
    if chunk_chat_id is None or chunk_chat_id == "":
        return True

    if chat_id is None:
        return False

    return str(chunk_chat_id) == str(chat_id)
