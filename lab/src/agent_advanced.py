from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    accumulate_facts_from_messages,
    build_recall_answer,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with 3 memory layers:
    1. within-session recent messages
    2. persistent per-user `User.md`
    3. compact summary memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._scoped_threads_by_thread_id: dict[str, set[str]] = {}
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._scoped_threads_by_thread_id.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between deterministic offline mode and optional live mode."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped_ids = self._scoped_threads_by_thread_id.get(thread_id)
        if not scoped_ids:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(sid) for sid in scoped_ids)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced pipeline:
        extract facts -> update User.md -> append user -> measure prompt -> respond -> append assistant -> count tokens.
        """

        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_id, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(scoped_id, "assistant", reply_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate total prompt tokens carried into the current turn:
        persistent `User.md` + compact summary + recent kept messages (which already include current user turn once).
        """

        profile_text = self.profile_store.read_text(user_id)
        scoped_id = f"{user_id}::{thread_id}"
        ctx = self.compact_memory.context(scoped_id)

        total = estimate_tokens(profile_text)
        total += estimate_tokens(str(ctx.get("summary", "")))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        if int(self.config.compact_keep_messages) <= 0:
            # If keep_messages is 0, current user turn was compacted out of recent messages; count it once.
            pass
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer grounded in persisted `User.md`, compact summary, and recent messages."""

        persisted_facts, _ = self.profile_store.read_facts(user_id)
        scoped_id = f"{user_id}::{thread_id}"
        ctx = self.compact_memory.context(scoped_id)
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        # Combine persisted facts with any transient facts from recent messages (persisted facts take precedence for stability)
        combined_facts = accumulate_facts_from_messages(recent_messages[:-1])
        combined_facts.update(persisted_facts)

        recall_reply = build_recall_answer(
            message=message,
            facts=combined_facts,
            summary=str(ctx.get("summary", "")),
            empty_fallback="Mình chưa có thông tin phù hợp trong hồ sơ người dùng.",
        )
        if recall_reply is not None:
            return recall_reply

        if extract_profile_updates(message):
            return "Đã cập nhật thông tin vào hồ sơ cá nhân."
        return "Đã tiếp nhận nội dung."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
