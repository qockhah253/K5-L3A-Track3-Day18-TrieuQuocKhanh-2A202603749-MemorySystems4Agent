from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
import time
from typing import Any
import unicodedata
import warnings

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


def run_bonus_b1_b2_experiments(base_config: LabConfig) -> str:
    """Run controlled offline ablations for Bonus B1 (Confidence Threshold) and Bonus B2 (Memory Decay)."""

    sections: list[str] = []

    # 1. Bonus B1: Confidence threshold before/after on conversations containing tentative noise
    b1_convs = [
        {
            "id": "b1-tentative-01",
            "user_id": "khanh_b1",
            "turns": [
                "Chào bạn, mình tên là Quốc Khánh.",
                "Hiện tại mình đang sống ở Huế và làm MLOps engineer.",
                "Mình nuôi một bé mèo Anh lông ngắn.",
                "Có lẽ sắp tới mình chuyển sang sống ở Đà Lạt, mình chưa chắc lắm.",
                "Hình như nghề hợp hơn là data analyst, mình đang phân vân thôi.",
            ],
            "recall_questions": [
                {
                    "question": "Hiện tại mình đang ở đâu và làm nghề gì?",
                    "expected_contains": ["Huế", "MLOps engineer"],
                },
                {
                    "question": "Mình tên gì và mình nuôi con gì?",
                    "expected_contains": ["Quốc Khánh", "mèo Anh"],
                },
            ],
        }
    ]

    b1_rows = []
    for label, threshold in [
        ("Threshold 0.30 (Permissive / Before)", 0.30),
        ("Threshold 0.70 (Balanced / Default)", 0.70),
        ("Threshold 0.90 (Strict)", 0.90),
    ]:
        with tempfile.TemporaryDirectory(prefix="day18_b1_") as td:
            cfg = replace(base_config, state_dir=Path(td), confidence_threshold=threshold)
            agent = AdvancedAgent(cfg, force_offline=True)
            row = run_agent_benchmark(label, agent, b1_convs, cfg)
            profile_txt = agent.profile_store.read_text("khanh_b1").casefold()
            false_overwrite = int("đà lạt" in profile_txt or "data analyst" in profile_txt)
            b1_rows.append(
                [
                    label,
                    f"{threshold:.2f}",
                    f"{row.recall_score:.2f}",
                    f"{row.response_quality:.2f}",
                    false_overwrite,
                    row.memory_growth_bytes,
                ]
            )

    b1_table = tabulate(
        b1_rows,
        headers=[
            "Configuration",
            "Confidence threshold",
            "Cross-session recall",
            "Response quality",
            "False tentative overwrites",
            "Memory growth (bytes)",
        ],
        tablefmt="github",
    )
    sections.append(f"## Bonus B1 — Confidence Threshold Ablation\n\n{b1_table}")

    # 2. Bonus B2: Controlled Memory Decay on the 10-conversation Standard Benchmark (101 turns)
    standard = load_conversations(base_config.data_dir / "conversations.json")
    b2_rows = []
    for label, ttl in [
        ("No Decay (TTL = None)", None),
        ("Controlled Decay (TTL = 35 turns)", 35.0),
        ("Aggressive Decay (TTL = 8 turns)", 8.0),
    ]:
        with tempfile.TemporaryDirectory(prefix="day18_b2_") as td:
            cfg = replace(base_config, state_dir=Path(td))
            agent = AdvancedAgent(cfg, force_offline=True, decay_ttl_turns=ttl)
            row = run_agent_benchmark(label, agent, standard, cfg)
            b2_rows.append(
                [
                    label,
                    "Inf" if ttl is None else f"{ttl:.0f}",
                    f"{row.recall_score:.2f}",
                    f"{row.response_quality:.2f}",
                    row.memory_growth_bytes,
                    row.prompt_tokens_processed,
                ]
            )

    b2_table = tabulate(
        b2_rows,
        headers=[
            "Decay Policy",
            "Half-life (turns)",
            "Cross-session recall",
            "Response quality",
            "Memory growth (bytes)",
            "Prompt tokens processed",
        ],
        tablefmt="github",
    )
    sections.append(
        f"## Bonus B2 — Controlled Memory Decay on Standard Suite (101 turns)\n\n{b2_table}"
    )

    return "\n\n".join(sections)


def run_live_vs_offline_comparison(base_config: LabConfig, max_convs: int = 2) -> str:
    """Compare Offline vs Live LLM mode on a subset of synthetic conversations without exposing secrets (Bonus B3)."""

    warnings.filterwarnings("ignore", category=UserWarning)
    if not base_config.live_mode:
        raise RuntimeError(
            "Live mode is not active. Set LLM_PROVIDER, LLM_MODEL, and provider credentials in environment (and unset LAB_FORCE_OFFLINE)."
        )

    all_standard = load_conversations(base_config.data_dir / "conversations.json")
    selected_ids = {"conv-01", "conv-03", "conv-06"}
    subset = [c for c in all_standard if c.get("id") in selected_ids][:max_convs]
    ids_str = ", ".join(f"`{c['id']}`" for c in subset)
    n_turns = sum(len(c.get("turns", [])) for c in subset)
    n_recalls = sum(len(c.get("recall_questions", [])) for c in subset)

    comparison_rows = []
    sample_outputs: list[str] = []

    for mode_label, force_off in [("Offline", True), ("Live", False)]:
        with tempfile.TemporaryDirectory(prefix=f"day18_{mode_label.lower()}_") as td:
            cfg = replace(base_config, state_dir=Path(td))
            for agent_label, agent_cls in [("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)]:
                t0 = time.perf_counter()
                agent = agent_cls(cfg, force_offline=force_off)
                row = run_agent_benchmark(f"{agent_label} ({mode_label})", agent, subset, cfg)
                elapsed = time.perf_counter() - t0

                provider_in_total = 0
                if not force_off:
                    if hasattr(agent, "sessions"):
                        provider_in_total = sum(
                            s.provider_input_tokens for s in agent.sessions.values()
                        )
                    elif hasattr(agent, "thread_provider_prompt_tokens"):
                        provider_in_total = sum(agent.thread_provider_prompt_tokens.values())

                comparison_rows.append(
                    [
                        f"{agent_label} ({mode_label})",
                        row.agent_tokens_only,
                        row.prompt_tokens_processed,
                        provider_in_total if not force_off else "N/A (offline)",
                        f"{row.recall_score:.2f}",
                        f"{row.response_quality:.2f}",
                        row.memory_growth_bytes,
                        f"{elapsed:.2f}s",
                    ]
                )

                if agent_label == "Advanced":
                    probe = agent.reply(
                        subset[0]["user_id"],
                        f"sample-probe-{mode_label.lower()}",
                        "Hiện tại mình tên gì, đang ở đâu và làm nghề gì?",
                    )
                    ans_clean = " ".join(str(probe["response"]).splitlines())
                    sample_outputs.append(f"- Advanced ({mode_label}): {ans_clean}")

    header_info = (
        f"## Bonus B3 — Offline vs Live Comparison\n"
        f"- Provider: `{base_config.model.provider}` | Model: `{base_config.model.model_name}` | Temperature: `{base_config.model.temperature}`\n"
        f"- Evaluated subset: {ids_str} — {n_turns} turns, {n_recalls} cross-session recall questions\n"
        f"- Credentials redacted: Yes (loaded from environment only)"
    )
    table_str = tabulate(
        comparison_rows,
        headers=[
            "Agent (Mode)",
            "Agent tokens (est)",
            "Prompt tokens (est)",
            "Provider input tokens (API)",
            "Cross-session recall",
            "Response quality",
            "Memory growth (bytes)",
            "Wall time",
        ],
        tablefmt="github",
    )
    samples_str = "### Sample Cross-Session Post-Correction Responses\n" + "\n".join(sample_outputs)
    return f"{header_info}\n\n{table_str}\n\n{samples_str}"


def main() -> None:
    """Run Standard and Long-Context Stress suites by default, or optional bonus suites via CLI flags."""

    parser = argparse.ArgumentParser(description="Day18 Track3 Memory Benchmark Runner")
    parser.add_argument("--bonus", action="store_true", help="Run offline Bonus B1 & B2 ablation experiments")
    parser.add_argument("--live-compare", action="store_true", help="Run Bonus B3 Offline vs Live comparison")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    if args.bonus:
        print(run_bonus_b1_b2_experiments(config))
        return

    if args.live_compare:
        print(run_live_vs_offline_comparison(config))
        return

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_isolated_suite("Standard Benchmark", standard, config))
    print()
    print(_run_isolated_suite("Long-Context Stress Benchmark", stress, config))


if __name__ == "__main__":
    main()
