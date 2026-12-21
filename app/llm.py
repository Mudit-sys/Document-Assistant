"""Model factory and process-wide LLM provider selection.

Cached accessors for embeddings, chat LLMs (keyed by provider + model +
temperature), and the reranker. The selected provider/model is process-wide so
all pipelines use the same runtime choice until the config API changes it.
"""

import os

# Limit threading to save RAM on memory-constrained servers (512MB)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["ORT_INTRA_OP_NUM_THREADS"] = "1"
os.environ["ORT_INTER_OP_NUM_THREADS"] = "1"
os.environ["MALLOC_TRIM_THRESHOLD_"] = "131072"

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_groq import ChatGroq

from app import config

_PROVIDER_LABELS = {
    "groq": "Groq",
    "nvidia": "NVIDIA NIM",
}
_PROVIDER_KEY_ENV = {
    "groq": "GROQ_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}
_PROVIDER_KEY_ATTR = {
    "groq": "GROQ_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}
_INITIAL_CONFIG_KEYS = {
    provider: getattr(config, attr, None)
    for provider, attr in _PROVIDER_KEY_ATTR.items()
}


class ProviderNotConfiguredError(RuntimeError):
    """Raised when a provider cannot be used because its API key is missing."""


def _normalize_provider(provider: str | None) -> str:
    return (provider or "").strip().lower()


def _provider_api_key(provider: str) -> str | None:
    """Read the current key without exposing it, while allowing env isolation.

    Config values are captured at import time. Prefer the live environment so
    tests and process managers can change it, but honor an explicitly patched
    config attribute for embedders that configure the app that way.
    """
    config_value = getattr(config, _PROVIDER_KEY_ATTR[provider], None)
    if config_value != _INITIAL_CONFIG_KEYS[provider]:
        return config_value
    return os.getenv(_PROVIDER_KEY_ENV[provider])


def is_provider_configured(provider: str) -> bool:
    """Return whether a known provider currently has a non-blank API key."""
    provider = _normalize_provider(provider)
    if provider not in _PROVIDER_LABELS:
        return False
    value = _provider_api_key(provider)
    return bool(value and value.strip())


def get_selected_provider_key_env() -> str:
    """Return the environment variable used by the current provider."""
    return _PROVIDER_KEY_ENV.get(_selected_provider, "GROQ_API_KEY")


def is_selected_provider_configured() -> bool:
    """Return whether the current provider can make LLM calls."""
    return is_provider_configured(_selected_provider)


def _models_for_provider(provider: str) -> list[dict]:
    if provider == "groq":
        return config.GROQ_MODELS
    if provider == "nvidia":
        return config.NVIDIA_MODELS
    raise ValueError(f"Unknown LLM provider: {provider}")


def get_provider_catalog() -> list[dict]:
    """Return the public provider/model catalog with secret-free key status."""
    catalog = []
    for provider, label in _PROVIDER_LABELS.items():
        catalog.append(
            {
                "id": provider,
                "label": label,
                "configured": is_provider_configured(provider),
                "models": [
                    {"id": model["id"], "label": model["label"]}
                    for model in _models_for_provider(provider)
                ],
            }
        )
    return catalog


def get_selected_provider() -> str:
    return _selected_provider


def get_selected_model() -> str:
    return _selected_model


def get_llm_config() -> dict:
    """Return the exact public runtime-selection payload used by the API."""
    return {
        "provider": _selected_provider,
        "model": _selected_model,
        "providers": get_provider_catalog(),
    }


def set_selected_llm(provider: str, model: str) -> dict:
    """Validate and update the process-wide provider/model selection.

    Unknown providers/models raise ValueError (HTTP 400 at the API boundary).
    Known providers without a configured key raise ProviderNotConfiguredError
    (HTTP 409), and the current selection is left unchanged.
    """
    global _selected_provider, _selected_model

    provider = _normalize_provider(provider)
    if provider not in _PROVIDER_LABELS:
        raise ValueError(f"Unknown LLM provider: {provider or '(missing)'}")

    if not isinstance(model, str) or not any(
        candidate["id"] == model for candidate in _models_for_provider(provider)
    ):
        raise ValueError(f"Unknown model '{model}' for provider '{provider}'.")

    if not is_provider_configured(provider):
        env_name = _PROVIDER_KEY_ENV[provider]
        raise ProviderNotConfiguredError(
            f"{env_name} is not configured on the backend."
        )

    _selected_provider = provider
    _selected_model = model

    # Cached chains/graphs hold the previous provider's LLM objects. Clear them
    # so the next request rebuilds with the new provider/model.
    from app.state import brain

    brain.rag_chain = None
    brain.graph = None
    return get_llm_config()


def _initial_provider() -> str:
    provider = _normalize_provider(getattr(config, "LLM_PROVIDER", "groq"))
    return provider if provider in _PROVIDER_LABELS else "groq"


def _initial_model(provider: str) -> str:
    if provider == "nvidia":
        return config.NVIDIA_MODEL
    return config.GROQ_MODEL


_embeddings = None
_selected_provider = _initial_provider()
_selected_model = _initial_model(_selected_provider)
_llm_cache: dict[tuple[str, str, float, int | None], object] = {}
_reranker = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        print(f"Loading shared embedding model: {config.EMBEDDING_MODEL}...")
        _embeddings = FastEmbedEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embeddings


def get_llm(model_name=None, temperature=0.4, max_tokens=None):
    """Build or reuse the selected provider's chat model.

    An explicit model_name overrides only the model, preserving the selected
    provider. This keeps older call sites that pass a model directly working.
    max_tokens is optional so short helper generations can stay within provider
    rate-limit budgets.
    """
    provider = _selected_provider
    if provider not in _PROVIDER_LABELS:
        raise ValueError(f"Unknown LLM provider: {provider}")

    model_name = model_name or _selected_model
    key = (provider, model_name, float(temperature), max_tokens)
    if key not in _llm_cache:
        if provider == "nvidia":
            api_key = _provider_api_key("nvidia")
            if not api_key or not api_key.strip():
                raise ProviderNotConfiguredError(
                    "NVIDIA_API_KEY is not configured on the backend."
                )
            try:
                from langchain_nvidia_ai_endpoints import ChatNVIDIA
            except ImportError as exc:
                raise RuntimeError(
                    "The NVIDIA provider requires langchain-nvidia-ai-endpoints."
                ) from exc

            base_url = os.getenv("NVIDIA_BASE_URL") or config.NVIDIA_BASE_URL
            print(
                f"Initializing shared LLM: {model_name} "
                f"(provider={provider}, temperature={temperature})..."
            )
            nvidia_kwargs = {
                "model": model_name,
                "temperature": temperature,
                "api_key": api_key,
                "base_url": base_url,
            }
            if max_tokens is not None:
                nvidia_kwargs["max_completion_tokens"] = max_tokens
            _llm_cache[key] = ChatNVIDIA(**nvidia_kwargs)
        else:
            print(
                f"Initializing shared LLM: {model_name} "
                f"(provider={provider}, temperature={temperature})..."
            )
            groq_kwargs = {
                "temperature": temperature,
                "model_name": model_name,
                "request_timeout": config.AGENT_TOTAL_TIMEOUT_S,
            }
            if max_tokens is not None:
                groq_kwargs["max_tokens"] = max_tokens
            _llm_cache[key] = ChatGroq(**groq_kwargs)
    return _llm_cache[key]


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        print(f"Loading shared reranker: {config.RERANKER_MODEL}...")
        _reranker = CrossEncoder(config.RERANKER_MODEL)
    return _reranker