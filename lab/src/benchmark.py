from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON benchmark conversations from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings match, 0.5 if partial, 0.0 if none or expected empty."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    matched = sum(1 for item in expected if _norm(item) and _norm(item) in norm_answer)
    if matched == len(expected):
        return 1.0
    if matched > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline heuristic quality score in [0.0, 5.0].

    Formula (max 5.0):
    - Fact coverage (0..3.0): 3.0 * (matched_expected / len(expected)), or 1.5 if expected is empty.
    - Non-abstention & completeness (0..1.0): 0.0 if abstaining ("chưa có thông tin", "không biết"...),
      else 1.0 when length >= 12 chars (0.5 for very short fragments).
    - Conciseness & formatting (0..1.0):
      +0.5 if 3 <= estimate_tokens(answer) <= 80 (else +0.2)
      +0.5 if punctuated/structured with '.', '!', '- ', or ': ' (else +0.2)
    """

    if not answer or not answer.strip():
        return 0.0

    cleaned = answer.strip()
    norm_answer = _norm(cleaned)

    if expected:
        matched = sum(1 for item in expected if _norm(item) and _norm(item) in norm_answer)
        fact_score = 3.0 * (matched / len(expected))
    else:
        fact_score = 1.5

    abstentions = ("chưa có thông tin", "chưa có thông tin phù hợp", "không biết", "chưa rõ", "không nhớ")
    if any(phrase in norm_answer for phrase in abstentions):
        info_score = 0.0
    elif len(cleaned) >= 12:
        info_score = 1.0
    else:
        info_score = 0.5

    toks = estimate_tokens(cleaned)
    concise_score = 0.5 if 3 <= toks <= 80 else 0.2
    struct_score = 0.5 if (cleaned.endswith((".", "!")) or "- " in cleaned or ": " in cleaned) else 0.2

    total = min(5.0, max(0.0, fact_score + info_score + concise_score + struct_score))
    return round(total, 2)


def run_agent_benchmark(
    agent_name: str,
    agent: Any,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations using the unified benchmark protocol."""

    seen_users: list[str] = []
    initial_memory_bytes: dict[str, int] = {}
    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))

        if user_id not in initial_memory_bytes:
            initial_memory_bytes[user_id] = int(agent.memory_file_size(user_id))
            seen_users.append(user_id)

        turns = conv.get("turns", [])
        if turns:
            train_thread = f"{agent_name}-train-{conv_idx:02d}-{conv_id}"
            all_threads.append(train_thread)
            for turn in turns:
                agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}-recall-{conv_idx:02d}-{q_idx:02d}-{conv_id}"
            all_threads.append(recall_thread)
            question = str(item["question"])
            expected = list(item.get("expected_contains", []))

            reply = agent.reply(user_id, recall_thread, question)
            answer_text = str(reply.get("response", ""))

            recall_scores.append(recall_points(answer_text, expected))
            quality_scores.append(heuristic_quality(answer_text, expected))

    agent_tokens_only = sum(int(agent.token_usage(tid)) for tid in all_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(tid)) for tid in all_threads)
    compactions = sum(int(agent.compaction_count(tid)) for tid in all_threads)
    memory_growth_bytes = sum(
        int(agent.memory_file_size(uid)) - initial_memory_bytes[uid] for uid in seen_users
    )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub Markdown table with the 6 required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_isolated_suite(title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> str:
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        base_row = run_agent_benchmark("Baseline", baseline, conversations, suite_config)
        adv_row = run_agent_benchmark("Advanced", advanced, conversations, suite_config)

    total_turns = sum(len(c.get("turns", [])) for c in conversations)
    total_recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    header = f"## {title} ({len(conversations)} conversations, {total_turns} turns, {total_recalls} recall questions)"
    return f"{header}\n\n{format_rows([base_row, adv_row])}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites with isolated clean state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_isolated_suite("Standard Benchmark", standard, config))
    print()
    print(_run_isolated_suite("Long-Context Stress Benchmark", stress, config))


if __name__ == "__main__":
    main()
