from __future__ import annotations

from dataclasses import dataclass
import os
import re
import time
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    accumulate_facts_from_messages,
    build_recall_answer,
    estimate_tokens,
    extract_profile_updates_with_confidence,
    is_recall_query,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with 3 core memory layers + Bonus B1/B2/B3 extensions:
    1. within-session recent messages
    2. persistent per-user `User.md` (filtered by B1 `confidence_threshold` and B2 controlled decay)
    3. compact summary memory for long threads
    4. optional live LLM mode with `User.md` tools, dynamic prompt injection, and compact middleware
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_ttl_turns: float | None = None,
        decay_min_retention: float = 0.35,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline

        env_ttl = os.getenv("MEMORY_DECAY_TTL_TURNS")
        resolved_ttl = (
            decay_ttl_turns
            if decay_ttl_turns is not None
            else (float(env_ttl) if env_ttl else None)
        )

        self.profile_store = UserProfileStore(
            root_dir=self.config.state_dir / "profiles",
            decay_ttl_turns=resolved_ttl,
            decay_min_retention=decay_min_retention,
        )
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_provider_prompt_tokens: dict[str, int] = {}
        self._scoped_threads_by_thread_id: dict[str, set[str]] = {}
        self._user_turn_clock: dict[str, int] = {}

        self.langchain_agent = None
        if not self.force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._scoped_threads_by_thread_id.setdefault(thread_id, set()).add(scoped)
        return scoped

    def _advance_user_turn(self, user_id: str) -> int:
        meta = self.profile_store.read_metadata(user_id)
        base_turn = max(self._user_turn_clock.get(user_id, 0), int(meta.get("turn", 0)))
        nxt = base_turn + 1
        self._user_turn_clock[user_id] = nxt
        return nxt

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between deterministic offline mode and optional live LLM mode."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def provider_prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_provider_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped_ids = self._scoped_threads_by_thread_id.get(thread_id)
        if not scoped_ids:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(sid) for sid in scoped_ids)

    def _ingest_and_prepare_turn(self, user_id: str, thread_id: str, message: str) -> tuple[str, int, dict[str, str]]:
        """Shared memory middleware: B1 confidence filtering -> B2 upsert/decay -> CP1 compact append -> prompt measurement."""

        turn_num = self._advance_user_turn(user_id)
        scored = extract_profile_updates_with_confidence(message)
        min_conf = float(self.config.confidence_threshold)

        accepted_updates = {k: val for k, (val, conf) in scored.items() if conf >= min_conf}
        accepted_confs = {k: conf for k, (_, conf) in scored.items() if conf >= min_conf}

        if accepted_updates:
            self.profile_store.upsert_facts(
                user_id,
                accepted_updates,
                confidences=accepted_confs,
                turn=turn_num,
            )

        if self.profile_store.decay_ttl_turns is not None:
            self.profile_store.apply_decay(user_id, current_turn=turn_num)

        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        return scoped_id, prompt_tokens, accepted_updates

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced pipeline."""

        scoped_id, prompt_tokens, accepted_updates = self._ingest_and_prepare_turn(
            user_id, thread_id, message
        )
        reply_text = self._offline_response(
            user_id, thread_id, message, had_updates=bool(accepted_updates)
        )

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
        persistent `User.md` + compact summary + recent kept messages.
        """

        profile_text = self.profile_store.read_text(user_id)
        scoped_id = f"{user_id}::{thread_id}"
        ctx = self.compact_memory.context(scoped_id)

        total = estimate_tokens(profile_text)
        total += estimate_tokens(str(ctx.get("summary", "")))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
        had_updates: bool | None = None,
    ) -> str:
        """Generate a deterministic answer grounded in persisted `User.md`, compact summary, and recent messages."""

        persisted_facts, _ = self.profile_store.read_facts(user_id)
        scoped_id = f"{user_id}::{thread_id}"
        ctx = self.compact_memory.context(scoped_id)
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        combined_facts: dict[str, str] = {}
        if not persisted_facts:
            combined_facts.update(accumulate_facts_from_messages(recent_messages[:-1]))
        combined_facts.update(persisted_facts)

        if is_recall_query(message):
            queried_keys = _detect_queried_fields(message, persisted_facts)
            if queried_keys:
                self.profile_store.record_access(
                    user_id,
                    queried_keys,
                    turn=self._user_turn_clock.get(user_id),
                )

        recall_reply = build_recall_answer(
            message=message,
            facts=combined_facts,
            summary=str(ctx.get("summary", "")),
            empty_fallback="Mình chưa có thông tin phù hợp trong hồ sơ người dùng.",
        )
        if recall_reply is not None:
            return recall_reply

        if had_updates is None:
            scored = extract_profile_updates_with_confidence(message)
            had_updates = any(conf >= self.config.confidence_threshold for _, conf in scored.values())

        if had_updates:
            return "Đã cập nhật thông tin vào hồ sơ cá nhân."
        return "Đã tiếp nhận nội dung."

    def _build_dynamic_system_prompt(self, user_id: str, scoped_id: str) -> str:
        profile_md = self.profile_store.read_text(user_id).strip()
        ctx = self.compact_memory.context(scoped_id)
        summary = str(ctx.get("summary", "")).strip()

        sections = [
            "Bạn là trợ lý AI cá nhân hóa (Advanced Agent) trả lời bằng tiếng Việt ngắn gọn, chính xác.",
            "Quy tắc quan trọng: luôn ưu tiên thông tin hiện tại trong User.md; không liệt kê thông tin cũ đã bị đính chính, không lấy câu đùa hoặc địa điểm đi họp/công tác tạm thời làm thông tin thật.",
        ]
        if profile_md:
            sections.append(f"Hồ sơ bền vững của người dùng (`User.md`):\n{profile_md}")
        else:
            sections.append("Hồ sơ bền vững (`User.md`): (chưa có dữ liệu)")
        if summary:
            sections.append(f"Tóm tắt ngữ cảnh cũ của phiên (Compact Memory):\n{summary}")
        return "\n\n".join(sections)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Live LLM pipeline with dynamic `User.md` + compact summary injection and `User.md` tools (Bonus B3)."""

        scoped_id, est_prompt_tokens, _ = self._ingest_and_prepare_turn(user_id, thread_id, message)

        ctx = self.compact_memory.context(scoped_id)
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        system_prompt = self._build_dynamic_system_prompt(user_id, scoped_id)

        bundle = self.langchain_agent
        chat_model = bundle["model"] if isinstance(bundle, dict) else bundle
        provider_in, reply_text = self._invoke_live_with_profile_tools(
            chat_model=chat_model,
            user_id=user_id,
            system_prompt=system_prompt,
            recent_messages=recent_messages,
        )

        reply_text = (reply_text or "").strip() or "Đã tiếp nhận nội dung."
        self.compact_memory.append(scoped_id, "assistant", reply_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + est_prompt_tokens
        )
        self.thread_provider_prompt_tokens[thread_id] = (
            self.thread_provider_prompt_tokens.get(thread_id, 0)
            + int(provider_in if provider_in is not None else est_prompt_tokens)
        )

        return {
            "response": reply_text,
            "prompt_tokens": est_prompt_tokens,
            "provider_input_tokens": provider_in,
            "mode": "live",
        }

    def _invoke_live_with_profile_tools(
        self,
        chat_model: Any,
        user_id: str,
        system_prompt: str,
        recent_messages: list[dict[str, str]],
    ) -> tuple[int | None, str]:
        """Execute compacted turn against live chat model with bound `User.md` read/write/edit tools."""

        try:
            from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
            from langchain_core.tools import tool
        except ImportError:
            msgs = [{"role": "system", "content": system_prompt}, *recent_messages]
            ai_msg = _invoke_with_backoff(lambda: chat_model.invoke(msgs))
            return input_tokens_from_usage([ai_msg]), message_text(ai_msg)

        store = self.profile_store
        turn_num = self._user_turn_clock.get(user_id, 1)

        @tool
        def read_user_profile() -> str:
            """Read persistent User.md markdown profile of the current user."""
            return store.read_text(user_id) or "(Hồ sơ trống)"

        @tool
        def upsert_user_profile_fact(field_key: str, value: str) -> str:
            """Write or update a stable concrete user fact in User.md. Never pass placeholders like 'chưa cập nhật' or 'đã thay đổi'."""
            norm_v = normalize_text(value).casefold()
            if not norm_v or any(
                bad in norm_v
                for bad in ("chưa cập nhật", "chưa rõ", "không rõ", "đã thay đổi", "unknown", "n/a")
            ):
                return "Ignored vague placeholder; keep existing concrete fact in User.md."
            store.upsert_facts(user_id, {field_key: value}, confidences={field_key: 0.9}, turn=turn_num)
            return f"Updated {field_key}={value}"

        @tool
        def edit_user_profile_text(search_text: str, replacement: str) -> str:
            """Replace one occurrence of search_text with replacement inside User.md."""
            changed = store.edit_text(user_id, search_text, replacement)
            return "Edited User.md" if changed else "search_text not found"

        tools = [read_user_profile, upsert_user_profile_fact, edit_user_profile_text]
        tool_map = {t.name: t for t in tools}

        lc_messages: list[Any] = [SystemMessage(content=system_prompt)]
        for item in recent_messages:
            if item.get("role") == "assistant":
                lc_messages.append(AIMessage(content=item.get("content", "")))
            else:
                lc_messages.append(HumanMessage(content=item.get("content", "")))

        model_with_tools = (
            chat_model.bind_tools(tools) if hasattr(chat_model, "bind_tools") else chat_model
        )

        generated_ai_msgs: list[Any] = []
        for _ in range(2):
            ai_msg = _invoke_with_backoff(lambda: model_with_tools.invoke(lc_messages))
            generated_ai_msgs.append(ai_msg)
            lc_messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                return input_tokens_from_usage(generated_ai_msgs), message_text(ai_msg)

            for call in tool_calls:
                t_name = call.get("name", "")
                t_args = call.get("args", {}) or {}
                t_id = call.get("id", t_name)
                target_tool = tool_map.get(t_name)
                if target_tool is not None:
                    out = target_tool.invoke(t_args)
                else:
                    out = f"Unknown tool: {t_name}"
                lc_messages.append(ToolMessage(content=str(out), tool_call_id=str(t_id)))

        final_ai = _invoke_with_backoff(lambda: chat_model.invoke(lc_messages))
        generated_ai_msgs.append(final_ai)
        return input_tokens_from_usage(generated_ai_msgs), message_text(final_ai)

    def _maybe_build_langchain_agent(self) -> Any:
        """Lazily initialize live chat model + optional `InMemorySaver` checkpointer via `build_chat_model`."""

        chat_model = build_chat_model(self.config.model)
        try:
            from langgraph.checkpoint.memory import InMemorySaver

            return {"kind": "live_tools", "model": chat_model, "checkpointer": InMemorySaver()}
        except ImportError:
            return {"kind": "live_tools", "model": chat_model, "checkpointer": None}


def _detect_queried_fields(message: str, facts: dict[str, str]) -> list[str]:
    low = normalize_text(message).casefold()
    triggers = (
        ("name", r"\b(?:tên\b|là ai\b)"),
        ("location", r"\b(?:ở đâu|nơi ở|đang sống|còn ở\b)"),
        ("profession", r"\b(?:nghề|làm gì|công việc)"),
        ("response_style", r"\b(?:style|kiểu trả lời|cách trả lời)"),
        ("interests", r"\b(?:quan tâm|sở thích|mối quan tâm)"),
        ("favorite_drink", r"\b(?:đồ uống|thức uống|uống gì)"),
        ("favorite_food", r"\b(?:món ăn|món yêu thích|ăn gì)"),
        ("pet", r"\b(?:nuôi con gì|nuôi gì|thú cưng|con gì)"),
    )
    found = [k for k, pat in triggers if k in facts and re.search(pat, low)]
    if not found and re.search(r"\b(?:tóm tắt|mô tả|về mình|là ai)\b", low):
        found = list(facts.keys())
    return found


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
