"""
sqlmind.llm.providers
------------------------
Provider-agnostic LLM interface for sqlmind.

Design goal: ANY LLM can be used with minimal boilerplate.

There are three ways to plug in an LLM:

1. **LangChain adapter** (recommended for LangGraph users) — pass any
   ``langchain_core.language_models.BaseChatModel`` instance::

       from langchain_openai import ChatOpenAI
       from sqlmind.llm import LangChainAdapter
       llm = LangChainAdapter(ChatOpenAI(model="gpt-4o"))

2. **OpenAI direct adapter** — no LangChain dependency::

       from sqlmind.llm import OpenAIAdapter
       llm = OpenAIAdapter(api_key="sk-...", model="gpt-4o")

3. **Anthropic direct adapter**::

       from sqlmind.llm import AnthropicAdapter
       llm = AnthropicAdapter(api_key="...", model="claude-3-5-sonnet-20241022")

4. **Custom adapter** — implement the ``LLMProvider`` protocol (3 methods) and
   pass your instance directly::

       class MyCustomLLM:
           def complete(self, messages, **kwargs): ...
           def complete_structured(self, messages, schema, **kwargs): ...

       agent = SQLAgent(connection=conn, llm=MyCustomLLM())

The ``make_provider`` factory auto-detects what you pass and wraps it::

    provider = make_provider(any_llm_object)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class LLMMessage:
    role: str   # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    content: str
    raw: Any = None  # original provider response object


# ---------------------------------------------------------------------------
# Protocol — the only contract sqlmind cares about
# ---------------------------------------------------------------------------

@runtime_checkable
class LLMProvider(Protocol):
    """Minimal protocol any LLM must satisfy to work with sqlmind.

    Implement these two methods and sqlmind will use your LLM everywhere.
    """

    def complete(
        self,
        messages: list[LLMMessage],
        **kwargs: Any,
    ) -> LLMResponse:
        """Send messages and return a plain-text completion."""
        ...

    def complete_structured(
        self,
        messages: list[LLMMessage],
        schema: type,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Send messages and return a dict conforming to `schema` (a Pydantic model).

        If the provider supports native structured output (e.g. OpenAI JSON mode),
        use it. Otherwise, parse JSON from the text response.
        """
        ...


# ---------------------------------------------------------------------------
# LangChain adapter (covers OpenAI, Anthropic, Google, Mistral, Ollama, etc.)
# ---------------------------------------------------------------------------

class LangChainAdapter:
    """Wraps any ``langchain_core.language_models.BaseChatModel``.

    This adapter gives sqlmind access to the entire LangChain model ecosystem
    (100+ providers) with zero extra configuration.

    Parameters
    ----------
    llm:
        Any LangChain ``BaseChatModel`` — ``ChatOpenAI``, ``ChatAnthropic``,
        ``ChatGoogleGenerativeAI``, ``ChatOllama``, etc.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm
        logger.debug("LangChainAdapter initialised with %s", type(llm).__name__)

    def complete(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        try:
            from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        except ImportError as exc:
            raise ImportError(
                "langchain-core is required. Install with: pip install sqlmind[langgraph]"
            ) from exc

        lc_messages = []
        for m in messages:
            if m.role == "system":
                lc_messages.append(SystemMessage(content=m.content))
            elif m.role == "user":
                lc_messages.append(HumanMessage(content=m.content))
            else:
                lc_messages.append(AIMessage(content=m.content))

        response = self._llm.invoke(lc_messages, **kwargs)
        content = response.content if hasattr(response, "content") else str(response)
        return LLMResponse(content=str(content), raw=response)

    def complete_structured(
        self, messages: list[LLMMessage], schema: type, **kwargs: Any
    ) -> dict[str, Any]:
        """Use LangChain's with_structured_output if available, else fallback to JSON parse."""
        try:
            structured_llm = self._llm.with_structured_output(schema, method="json_mode")  # type: ignore[attr-defined]
            try:
                from langchain_core.messages import HumanMessage, SystemMessage
            except ImportError as exc:
                raise ImportError("langchain-core is required.") from exc

            lc_messages = []
            for m in messages:
                if m.role == "system":
                    lc_messages.append(SystemMessage(content=m.content))
                else:
                    lc_messages.append(HumanMessage(content=m.content))

            result = structured_llm.invoke(lc_messages, **kwargs)
            if hasattr(result, "model_dump"):
                return result.model_dump()
            return dict(result)  # type: ignore[arg-type]

        except Exception as exc:  # noqa: BLE001
            logger.debug("Structured output failed, falling back to JSON parse: %s", exc)
            response = self.complete(messages, **kwargs)
            return _parse_json_from_text(response.content, schema)


# ---------------------------------------------------------------------------
# OpenAI direct adapter
# ---------------------------------------------------------------------------

class OpenAIAdapter:
    """Direct OpenAI adapter — no LangChain dependency.

    Parameters
    ----------
    api_key:
        OpenAI API key. Falls back to ``OPENAI_API_KEY`` env var if not provided.
    model:
        Model name, e.g. ``"gpt-4o"``, ``"gpt-4o-mini"``. Default: ``"gpt-4o"``.
    base_url:
        Custom base URL for OpenAI-compatible APIs (e.g. Together, Groq, LM Studio).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        base_url: Optional[str] = None,
        **client_kwargs: Any,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package required. Install with: pip install sqlmind[openai]"
            ) from exc
        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        kwargs.update(client_kwargs)
        self._client = OpenAI(**kwargs)
        self._model = model
        logger.debug("OpenAIAdapter initialised (model=%s)", model)

    def complete(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        oai_messages = [{"role": m.role, "content": m.content} for m in messages]
        response = self._client.chat.completions.create(
            model=self._model, messages=oai_messages, **kwargs  # type: ignore[arg-type]
        )
        content = response.choices[0].message.content or ""
        return LLMResponse(content=content, raw=response)

    def complete_structured(
        self, messages: list[LLMMessage], schema: type, **kwargs: Any
    ) -> dict[str, Any]:
        oai_messages = [{"role": m.role, "content": m.content} for m in messages]
        response = self._client.chat.completions.create(
            model=self._model,
            messages=oai_messages,  # type: ignore[arg-type]
            response_format={"type": "json_object"},
            **kwargs,
        )
        content = response.choices[0].message.content or "{}"
        return _parse_json_from_text(content, schema)


# ---------------------------------------------------------------------------
# Anthropic direct adapter
# ---------------------------------------------------------------------------

class AnthropicAdapter:
    """Direct Anthropic adapter — no LangChain dependency.

    Parameters
    ----------
    api_key:
        Anthropic API key. Falls back to ``ANTHROPIC_API_KEY`` env var if not provided.
    model:
        Model name, e.g. ``"claude-3-5-sonnet-20241022"``. Default: latest Sonnet.
    max_tokens:
        Max tokens in the response. Default: 4096.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        max_tokens: int = 4096,
    ) -> None:
        try:
            import anthropic as _anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package required. Install with: pip install sqlmind[anthropic]"
            ) from exc
        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        self._client = _anthropic.Anthropic(**kwargs)
        self._model = model
        self._max_tokens = max_tokens
        logger.debug("AnthropicAdapter initialised (model=%s)", model)

    def complete(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        # Anthropic separates system prompt from messages
        system_parts = [m.content for m in messages if m.role == "system"]
        user_messages = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        system_text = "\n\n".join(system_parts)

        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_text or "You are a helpful SQL assistant.",
            messages=user_messages,  # type: ignore[arg-type]
            **kwargs,
        )
        content = response.content[0].text if response.content else ""
        return LLMResponse(content=content, raw=response)

    def complete_structured(
        self, messages: list[LLMMessage], schema: type, **kwargs: Any
    ) -> dict[str, Any]:
        # Ask Claude to respond with JSON
        structured_messages = list(messages)
        structured_messages.append(
            LLMMessage(
                role="user",
                content="Respond with valid JSON only. No markdown, no explanation.",
            )
        )
        response = self.complete(structured_messages, **kwargs)
        return _parse_json_from_text(response.content, schema)


# ---------------------------------------------------------------------------
# Factory — auto-detect & wrap
# ---------------------------------------------------------------------------

def make_provider(llm: Any) -> LLMProvider:
    """Auto-detect the LLM type and return an appropriate adapter.

    Accepts:
    - Any sqlmind LLMProvider (returned as-is)
    - Any LangChain BaseChatModel → wrapped in LangChainAdapter
    - Any object with a ``complete`` method → used as-is (duck typing)

    Raises ValueError if the object cannot be used as an LLM provider.
    """
    # Already a provider
    if isinstance(llm, LLMProvider):
        return llm

    # LangChain model
    try:
        from langchain_core.language_models import BaseChatModel
        if isinstance(llm, BaseChatModel):
            return LangChainAdapter(llm)
    except ImportError:
        pass

    # Duck-type check: has complete() method
    if callable(getattr(llm, "complete", None)):
        logger.debug("Using %s as duck-typed LLMProvider", type(llm).__name__)
        return llm  # type: ignore[return-value]

    raise ValueError(
        f"Cannot use {type(llm).__name__!r} as an LLM provider. "
        "Either implement the LLMProvider protocol (complete + complete_structured methods), "
        "pass a LangChain BaseChatModel, or use OpenAIAdapter/AnthropicAdapter."
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_json_from_text(text: str, schema: type) -> dict[str, Any]:
    """Extract and parse JSON from an LLM response, with markdown fence stripping."""
    # Strip markdown code fences
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [line for line in lines if not line.startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find JSON object in the text
        import re
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            logger.error("Could not parse JSON from LLM response: %r", text[:200])
            data = {}

    # Validate/coerce against Pydantic schema if available
    if hasattr(schema, "model_validate"):
        try:
            instance = schema.model_validate(data)
            return instance.model_dump()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pydantic validation failed: %s", exc)

    return data  # type: ignore[return-value]
