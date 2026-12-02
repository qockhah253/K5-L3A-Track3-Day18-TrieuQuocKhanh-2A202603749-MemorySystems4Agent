from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from config import LabConfig, load_config
from memory_store import accumulate_facts_from_messages, build_recall_answer, estimate_tokens
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages

_BASELINE_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI Baseline chỉ sử dụng lịch sử trong phiên trò chuyện hiện tại. "
    "Nếu thông tin chưa được nhắc trong phiên này, hãy nói rõ bạn chưa có thông tin đó. "
    "Trả lời ngắn gọn, đúng trọng tâm bằng tiếng Việt."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    provider_input_tokens: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, isolated per thread_id, no persistent User.md."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None
        if not self.force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and update per-thread token counters."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def provider_prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.provider_input_tokens if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic within-thread offline responder."""

        session = self.sessions.setdefault(thread_id, SessionState())
        prior_facts = accumulate_facts_from_messages(session.messages)

        session.messages.append({"role": "user", "content": message})
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        recall_reply = build_recall_answer(
            message=message,
            facts=prior_facts,
            empty_fallback="Mình chưa có thông tin này trong phiên hội thoại hiện tại.",
        )
        if recall_reply is not None:
            reply_text = recall_reply
        else:
            updated_facts = accumulate_facts_from_messages(session.messages)
            if updated_facts != prior_facts:
                reply_text = "Đã ghi nhận thông tin trong phiên hiện tại."
            else:
                reply_text = "Đã tiếp nhận nội dung."

        session.messages.append({"role": "assistant", "content": reply_text})
        session.prompt_tokens_processed += turn_prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Live LLM path using `create_agent` + `InMemorySaver` or direct LangChain chat model (Bonus B3)."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        est_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        bundle = self.langchain_agent
        reply_text = ""
        provider_in: int | None = None

        if isinstance(bundle, dict) and bundle.get("kind") == "langgraph":
            graph_agent = bundle["agent"]
            result = _invoke_with_backoff(
                lambda: graph_agent.invoke(
                    {"messages": [{"role": "user", "content": message}]},
                    config={"configurable": {"thread_id": thread_id}},
                )
            )
            all_msgs = list(result.get("messages", []))
            generated = turn_messages(all_msgs)
            provider_in = input_tokens_from_usage(generated)
            reply_text = message_text(generated[-1]) if generated else ""
        else:
            model = bundle["model"] if isinstance(bundle, dict) else bundle
            lc_messages = _to_langchain_messages(_BASELINE_SYSTEM_PROMPT, session.messages)
            ai_msg = _invoke_with_backoff(lambda: model.invoke(lc_messages))
            provider_in = input_tokens_from_usage([ai_msg])
            reply_text = message_text(ai_msg)

        reply_text = (reply_text or "").strip() or "Đã tiếp nhận nội dung."
        session.messages.append({"role": "assistant", "content": reply_text})

        session.prompt_tokens_processed += est_prompt_tokens
        session.provider_input_tokens += int(provider_in if provider_in is not None else est_prompt_tokens)
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

        return {
            "response": reply_text,
            "prompt_tokens": est_prompt_tokens,
            "provider_input_tokens": provider_in,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self) -> Any:
        """Lazily build LangChain / LangGraph agent with `InMemorySaver` for optional live mode."""

        chat_model = build_chat_model(self.config.model)
        try:
            from langchain.agents import create_agent
            from langgraph.checkpoint.memory import InMemorySaver

            agent_graph = create_agent(
                model=chat_model,
                tools=[],
                checkpointer=InMemorySaver(),
                system_prompt=_BASELINE_SYSTEM_PROMPT,
            )
            return {"kind": "langgraph", "agent": agent_graph, "model": chat_model}
        except ImportError:
            return {"kind": "chat_model", "model": chat_model}


def _to_langchain_messages(system_prompt: str, history: list[dict[str, str]]) -> list[Any]:
    try:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        msgs: list[Any] = [SystemMessage(content=system_prompt)]
        for item in history:
            if item.get("role") == "assistant":
                msgs.append(AIMessage(content=item.get("content", "")))
            else:
                msgs.append(HumanMessage(content=item.get("content", "")))
        return msgs
    except ImportError:
        return [{"role": "system", "content": system_prompt}, *history]


def _invoke_with_backoff(fn, retries: int = 3, base_delay: float = 2.0):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            if attempt < retries - 1 and any(k in msg for k in ("429", "rate", "quota", "resource_exhausted")):
                time.sleep(base_delay * (attempt + 1))
                continue
            raise
