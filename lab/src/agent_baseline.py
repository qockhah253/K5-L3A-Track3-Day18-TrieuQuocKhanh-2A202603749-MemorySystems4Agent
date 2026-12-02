from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import accumulate_facts_from_messages, build_recall_answer, estimate_tokens
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, isolated per thread_id, no persistent User.md."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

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
        return self._reply_offline(thread_id, message)

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
