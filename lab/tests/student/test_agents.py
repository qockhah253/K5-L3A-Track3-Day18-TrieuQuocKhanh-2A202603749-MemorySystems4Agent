from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
import benchmark
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated LabConfig pointing state_dir to tmp_path with a low compaction threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read back, edited once per call, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")

    # Unseen user returns empty content and 0 bytes
    assert store.read_text("khanh_tq") == ""
    assert store.file_size("khanh_tq") == 0

    # Write and verify persistence across store instances
    written_path = store.write_text("khanh_tq", "- Nơi ở: Hà Nội\n- Ghi chú: Hà Nội mùa thu\n")
    assert written_path.exists()
    assert written_path == store.path_for("khanh_tq")
    store.write_text("other_user", "- Nơi ở: Cần Thơ\n")

    reloaded_store = UserProfileStore(tmp_path / "profiles")
    assert reloaded_store.read_text("khanh_tq") == "- Nơi ở: Hà Nội\n- Ghi chú: Hà Nội mùa thu\n"

    # edit_text replaces only the first occurrence and returns False when missing
    assert reloaded_store.edit_text("khanh_tq", "Hà Nội", "Hải Phòng") is True
    updated_content = reloaded_store.read_text("khanh_tq")
    assert updated_content == "- Nơi ở: Hải Phòng\n- Ghi chú: Hà Nội mùa thu\n"
    assert reloaded_store.edit_text("khanh_tq", "Chuỗi không có", "X") is False
    assert reloaded_store.file_size("khanh_tq") == len(updated_content.encode("utf-8"))

    # Other user's profile remains untouched, and unsafe user IDs are blocked
    assert reloaded_store.read_text("other_user") == "- Nơi ở: Cần Thơ\n"
    with pytest.raises(ValueError):
        reloaded_store.path_for("../escape_outside")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep exact recent messages, and preserve facts."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread_alpha", "user", "Mình tên là Triệu Quốc Khánh và đang sống ở Hải Phòng.")
    for idx in range(6):
        long_turn = (
            f"Lượt thảo luận kiến trúc hệ thống phân tán số {idx}: "
            + ("chi tiết thiết kế hàng đợi tin nhắn và bộ nhớ đệm " * 8)
        )
        manager.append("thread_alpha", "user", long_turn)

    recent_one = "Tin nhắn gần nhất thứ nhất cần giữ nguyên."
    recent_two = "Tin nhắn gần nhất thứ hai cần giữ nguyên."
    manager.append("thread_alpha", "user", recent_one)
    manager.append("thread_alpha", "assistant", recent_two)

    ctx = manager.context("thread_alpha")
    assert manager.compaction_count("thread_alpha") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_alpha")
    assert isinstance(ctx["summary"], str) and len(ctx["summary"].strip()) > 0
    assert "triệu quốc khánh" in ctx["summary"].casefold()
    assert "hải phòng" in ctx["summary"].casefold()
    assert ctx["messages"] == [
        {"role": "user", "content": recent_one},
        {"role": "assistant", "content": recent_two},
    ]

    # Another thread remains completely independent
    assert manager.compaction_count("thread_beta") == 0
    assert manager.context("thread_beta")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls facts across new threads/instances while BaselineAgent forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    teach_msg = (
        "Tôi tên là Hoàng Minh Đức. Hiện tôi đang sống ở Quy Nhơn và làm data scientist. "
        "Đồ uống yêu thích là trà ô long."
    )
    baseline.reply("duc_hm", "session_1", teach_msg)
    advanced.reply("duc_hm", "session_1", teach_msg)

    # Same session: both remember
    same_base = baseline.reply("duc_hm", "session_1", "Tôi tên gì và làm nghề gì?")["response"].casefold()
    same_adv = advanced.reply("duc_hm", "session_1", "Tôi tên gì và làm nghề gì?")["response"].casefold()
    assert "hoàng minh đức" in same_base and "data scientist" in same_base
    assert "hoàng minh đức" in same_adv and "data scientist" in same_adv

    # Fresh instance + fresh thread: Advanced recalls from User.md, Baseline forgets
    restarted_advanced = AdvancedAgent(cfg, force_offline=True)
    fresh_base = baseline.reply(
        "duc_hm",
        "session_2",
        "Nhắc lại tên, nơi ở hiện tại, nghề nghiệp và đồ uống yêu thích của tôi?",
    )["response"].casefold()
    fresh_adv = restarted_advanced.reply(
        "duc_hm",
        "session_2",
        "Nhắc lại tên, nơi ở hiện tại, nghề nghiệp và đồ uống yêu thích của tôi?",
    )["response"].casefold()

    assert "hoàng minh đức" not in fresh_base
    assert "quy nhơn" not in fresh_base
    assert baseline.memory_file_size("duc_hm") == 0

    assert "hoàng minh đức" in fresh_adv
    assert "quy nhơn" in fresh_adv
    assert "data scientist" in fresh_adv
    assert "trà ô long" in fresh_adv
    assert restarted_advanced.memory_file_size("duc_hm") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on an extended multi-turn thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for turn_idx in range(30):
        long_message = (
            f"Báo cáo vận hành cụm máy chủ tuần {turn_idx}: "
            + ("theo dõi độ trễ truy vấn, băng thông mạng và mức tiêu thụ bộ nhớ " * 9)
        )
        baseline.reply("ops_user", "long_ops_thread", long_message)
        advanced.reply("ops_user", "long_ops_thread", long_message)

    base_prompt = baseline.prompt_token_usage("long_ops_thread")
    adv_prompt = advanced.prompt_token_usage("long_ops_thread")

    assert advanced.compaction_count("long_ops_thread") >= 10
    assert baseline.compaction_count("long_ops_thread") == 0
    assert 0 < adv_prompt < base_prompt * 0.5
    assert baseline.token_usage("long_ops_thread") > 0
    assert advanced.token_usage("long_ops_thread") > 0


def test_out_of_dataset_corrections_noise_and_shared_thread_names(tmp_path: Path) -> None:
    """Out-of-dataset verification: reverse-order corrections, trip/joke noise, and multi-user thread isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    # User 1 teaches initial facts, then updates profession & location, plus adds trip/joke noise and a question
    agent.reply("user_linh", "shared_thread", "Em tên là Vũ Phương Linh. Em sống ở Cần Thơ và làm QA engineer.")
    agent.reply(
        "user_linh",
        "shared_thread",
        "Giờ em chuyển sang sống ở Đà Lạt chứ không còn ở Cần Thơ nữa. Em đã chuyển sang làm DevOps engineer.",
    )
    agent.reply("user_linh", "shared_thread", "Seoul chỉ là nơi đi công tác vài ngày, em không ở đó.")
    agent.reply("user_linh", "shared_thread", "Có lúc em nói đùa muốn chuyển sang làm bác sĩ, nhưng đó chỉ là câu đùa.")
    agent.reply("user_linh", "shared_thread", "Em có còn sống ở Cần Thơ hay làm QA engineer không?")

    # User 2 uses the EXACT same thread_id ("shared_thread") to test user-scoped thread isolation
    agent.reply("user_nam", "shared_thread", "Anh tên là Bùi Hải Nam. Anh sống ở Vũng Tàu và làm frontend developer.")

    ans_linh = agent.reply(
        "user_linh",
        "verify_linh",
        "Hiện tại em tên gì, đang sống ở đâu và làm nghề gì?",
    )["response"].casefold()
    ans_nam = agent.reply(
        "user_nam",
        "verify_nam",
        "Hiện tại anh tên gì, đang sống ở đâu và làm nghề gì?",
    )["response"].casefold()

    assert "vũ phương linh" in ans_linh
    assert "đà lạt" in ans_linh
    assert "devops engineer" in ans_linh
    for stale_or_other in ("cần thơ", "qa engineer", "seoul", "bác sĩ", "bùi hải nam", "vũng tàu"):
        assert stale_or_other not in ans_linh

    assert "bùi hải nam" in ans_nam
    assert "vũng tàu" in ans_nam
    assert "frontend developer" in ans_nam
    assert "vũ phương linh" not in ans_nam and "đà lạt" not in ans_nam


def test_benchmark_reproducibility_with_clean_state(tmp_path: Path) -> None:
    """Verify two consecutive benchmark runs produce identical deterministic metrics."""

    cfg = make_config(tmp_path)
    sample_convs = [
        {
            "id": "custom-01",
            "user_id": "tester",
            "turns": [
                "Mình tên là Phan Quốc Bảo.",
                "Mình đang sống ở Hải Phòng và làm backend developer.",
            ],
            "recall_questions": [
                {
                    "question": "Mình tên gì và đang ở đâu?",
                    "expected_contains": ["Phan Quốc Bảo", "Hải Phòng"],
                }
            ],
        }
    ]

    cfg_run1 = replace(cfg, state_dir=tmp_path / "run1")
    cfg_run2 = replace(cfg, state_dir=tmp_path / "run2")

    row1 = benchmark.run_agent_benchmark("Advanced", AdvancedAgent(cfg_run1, force_offline=True), sample_convs, cfg_run1)
    row2 = benchmark.run_agent_benchmark("Advanced", AdvancedAgent(cfg_run2, force_offline=True), sample_convs, cfg_run2)

    assert row1 == row2
    assert row1.recall_score == 1.0
    assert estimate_tokens("Kiểm tra bộ đếm") > 0
