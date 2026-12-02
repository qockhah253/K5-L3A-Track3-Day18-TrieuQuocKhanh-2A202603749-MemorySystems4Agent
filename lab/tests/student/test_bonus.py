from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
import agent_advanced as agent_advanced_mod
import agent_baseline as agent_baseline_mod
from config import LabConfig, load_config
from memory_store import extract_profile_updates_with_confidence, retention_score
from model_provider import ProviderConfig


def _isolated_config(tmp_path: Path, **overrides) -> LabConfig:
    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    defaults = {
        "state_dir": state_dir,
        "compact_threshold_tokens": 90,
        "compact_keep_messages": 2,
        "live_mode": False,
    }
    defaults.update(overrides)
    return replace(base, **defaults)


def test_b1_confidence_threshold_before_and_after(tmp_path: Path) -> None:
    """B1: Compare permissive (0.30) vs default (0.70) vs strict (0.90) confidence thresholds."""

    confirmed = "Hiện tại mình đang sống ở Huế."
    standard = "Mình nuôi một bé mèo tam thể."
    tentative = "Có lẽ mình chuyển sang sống ở Đà Lạt, mình chưa chắc lắm."

    scored_tentative = extract_profile_updates_with_confidence(tentative)
    scored_confirmed = extract_profile_updates_with_confidence(confirmed)
    assert scored_tentative["location"][1] < 0.70
    assert scored_confirmed["location"][1] >= 0.90

    # Before (permissive threshold = 0.30): tentative utterance overwrites confirmed location
    cfg_permissive = _isolated_config(tmp_path / "permissive", confidence_threshold=0.30)
    agent_perm = AdvancedAgent(cfg_permissive, force_offline=True)
    agent_perm.reply("u1", "t1", confirmed)
    agent_perm.reply("u1", "t1", tentative)
    ans_perm = agent_perm.reply("u1", "t_check", "Hiện tại mình đang ở đâu?")["response"].casefold()
    assert "đà lạt" in ans_perm and "huế" not in ans_perm

    # After (default threshold = 0.70): tentative utterance is blocked, confirmed location stays intact
    cfg_default = _isolated_config(tmp_path / "default", confidence_threshold=0.70)
    agent_def = AdvancedAgent(cfg_default, force_offline=True)
    agent_def.reply("u1", "t1", confirmed)
    agent_def.reply("u1", "t1", standard)
    agent_def.reply("u1", "t1", tentative)
    ans_def = agent_def.reply("u1", "t_check", "Hiện tại mình đang ở đâu và nuôi con gì?")["response"].casefold()
    assert "huế" in ans_def and "mèo tam thể" in ans_def
    assert "đà lạt" not in ans_def

    # Strict threshold = 0.90: standard casual statement (0.85) is also filtered, only explicit (>=0.90) kept
    cfg_strict = _isolated_config(tmp_path / "strict", confidence_threshold=0.90)
    agent_strict = AdvancedAgent(cfg_strict, force_offline=True)
    agent_strict.reply("u1", "t1", confirmed)
    agent_strict.reply("u1", "t1", standard)
    ans_strict = agent_strict.reply("u1", "t_check", "Hiện tại mình đang ở đâu và nuôi con gì?")["response"].casefold()
    assert "huế" in ans_strict
    assert "mèo tam thể" not in ans_strict


def test_b2_controlled_decay_preserves_reinforced_and_prunes_stale(tmp_path: Path) -> None:
    """B2: Deterministic turn/frequency decay keeps reinforced facts and prunes unreinforced stale facts."""

    # Verify mathematical property: reinforcement stretches effective half-life
    unreinforced = retention_score(0.85, elapsed_turns=12, reinforcements=0, accesses=0, half_life_turns=5.0)
    reinforced = retention_score(0.85, elapsed_turns=12, reinforcements=3, accesses=2, half_life_turns=5.0)
    assert unreinforced < 0.35 < reinforced

    cfg = _isolated_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True, decay_ttl_turns=5.0, decay_min_retention=0.35)

    # Turn 1: learn identity + two preferences (drink & food)
    agent.reply(
        "user_decay",
        "s1",
        "Mình tên là Trần Quốc Tuấn. Đồ uống yêu thích là cà phê đen. Món ăn yêu thích là bún bò.",
    )
    size_after_initial = agent.memory_file_size("user_decay")
    assert size_after_initial > 0

    # Over 12 subsequent turns, reinforce drink twice, never mention food again
    for step in range(12):
        if step in (3, 7):
            agent.reply("user_decay", "s1", "Đồ uống yêu thích là cà phê đen.")
        else:
            agent.reply("user_decay", "s1", f"Trao đổi công việc kỹ thuật thường ngày lượt {step}.")

    ans = agent.reply(
        "user_decay",
        "s_fresh",
        "Nhắc lại tên, đồ uống yêu thích và món ăn yêu thích của mình?",
    )["response"].casefold()

    # Core identity (protected) and reinforced drink survive; unreinforced food decayed!
    assert "trần quốc tuấn" in ans
    assert "cà phê đen" in ans
    assert "bún bò" not in ans
    assert agent.memory_file_size("user_decay") < size_after_initial


def test_b2_aggressive_decay_risk_forgets_still_valid_fact(tmp_path: Path) -> None:
    """B2: Demonstrate the trade-off risk where overly short half-life forgets a still-true fact."""

    cfg = _isolated_config(tmp_path)
    agent_no_decay = AdvancedAgent(cfg, force_offline=True, decay_ttl_turns=None)
    cfg_agg = _isolated_config(tmp_path / "agg")
    agent_aggressive = AdvancedAgent(cfg_agg, force_offline=True, decay_ttl_turns=3.0, decay_min_retention=0.35)

    intro = "Mình tên là Lê Thu Hà. Nghề nghiệp hiện tại là data analyst."
    agent_no_decay.reply("ha_lt", "t1", intro)
    agent_aggressive.reply("ha_lt", "t1", intro)

    for idx in range(9):
        filler = f"Thảo luận về tối ưu bảng biểu báo cáo tuần {idx}."
        agent_no_decay.reply("ha_lt", "t1", filler)
        agent_aggressive.reply("ha_lt", "t1", filler)

    ans_keep = agent_no_decay.reply("ha_lt", "recall", "Hiện tại mình làm nghề gì?")["response"].casefold()
    ans_lost = agent_aggressive.reply("ha_lt", "recall", "Hiện tại mình làm nghề gì?")["response"].casefold()

    assert "data analyst" in ans_keep
    assert "data analyst" not in ans_lost


def test_b3_live_mode_provider_wiring_and_token_accounting_offline_mock(tmp_path: Path, monkeypatch) -> None:
    """B3: Verify live mode routes through `build_chat_model`, injects `User.md`, and tracks provider usage."""

    class FakeAIMessage:
        def __init__(self, content: str, input_tokens: int):
            self.type = "ai"
            self.content = content
            self.usage_metadata = {"input_tokens": input_tokens, "output_tokens": 12}
            self.tool_calls = []

    class FakeChatModel:
        def __init__(self):
            self.seen_prompts: list[str] = []

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            joined = "\n".join(
                str(getattr(m, "content", m.get("content", "") if isinstance(m, dict) else m))
                for m in messages
            )
            self.seen_prompts.append(joined)
            if "Lan Anh" in joined:
                return FakeAIMessage("Bạn là Lan Anh, đang sống ở Huế.", input_tokens=96)
            return FakeAIMessage("Mình chưa có thông tin về tên của bạn.", input_tokens=42)

    fake_base_model = FakeChatModel()
    fake_adv_model = FakeChatModel()

    monkeypatch.setattr(agent_baseline_mod, "build_chat_model", lambda cfg: fake_base_model)
    monkeypatch.setattr(agent_advanced_mod, "build_chat_model", lambda cfg: fake_adv_model)

    live_cfg = _isolated_config(
        tmp_path,
        live_mode=True,
        model=ProviderConfig(provider="gemini", model_name="gemini-2.5-flash", temperature=0.0, api_key="mock"),
    )

    base = BaselineAgent(live_cfg, force_offline=False)
    adv = AdvancedAgent(live_cfg, force_offline=False)

    r_base_1 = base.reply("u_live", "s1", "Mình tên là Lan Anh và đang sống ở Huế.")
    r_adv_1 = adv.reply("u_live", "s1", "Mình tên là Lan Anh và đang sống ở Huế.")
    assert r_base_1["mode"] == "live" and r_adv_1["mode"] == "live"

    # Ask in a fresh session s2: Baseline does not inject User.md, Advanced injects persisted User.md
    r_base_2 = base.reply("u_live", "s2", "Mình tên gì và đang ở đâu?")
    r_adv_2 = adv.reply("u_live", "s2", "Mình tên gì và đang ở đâu?")

    assert "lan anh" not in r_base_2["response"].casefold()
    assert "lan anh" in r_adv_2["response"].casefold() and "huế" in r_adv_2["response"].casefold()
    assert adv.provider_prompt_token_usage("s2") == 96
    assert base.provider_prompt_token_usage("s2") == 42
