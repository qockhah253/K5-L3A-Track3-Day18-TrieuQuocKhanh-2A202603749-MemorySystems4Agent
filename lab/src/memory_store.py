from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_MERGEABLE_FIELDS = {"response_style", "interests"}

_QUESTION_TAIL_RE = re.compile(
    r"\b(?:phải không|đúng không|hay không|còn không|là gì|tên gì|nghề gì|"
    r"ở đâu|con gì|như thế nào|thế nào|là ai|biết [^\n.!?]+ không)\s*[.!?]?$",
    re.IGNORECASE,
)
_QUESTION_HEAD_RE = re.compile(
    r"^(?:bạn có biết|bạn biết|bạn có thể nhắc|nhắc lại giúp|hãy nhắc lại|"
    r"tóm tắt ngắn về mình|cho mình hỏi|bạn thử nhớ lại xem)\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,|;|—|\bnhưng\b|\bchứ\b|\bmà\b|\bcòn\b|\bdù\b|\bmặc dù\b|\bvì\b)\s*",
    re.IGNORECASE,
)

_NEGATED_OR_RETRACTED_RE = re.compile(
    r"\b(?:không còn|không sống|không ở|không phải|không làm|không thích|không muốn|"
    r"chưa chuyển|đừng lấy|đừng nói|đừng nhắc|lúc đầu|trước đây|trước đó|"
    r"từng ở|từng làm|thông tin cũ|ví dụ cũ|nghề cũ|nơi cũ)\b",
    re.IGNORECASE,
)

_JOKE_CLAUSE_RE = re.compile(
    r"\b(?:câu đùa|đùa thôi|nói đùa|chỉ đùa|đùa với|nói vui|giả sử)\b",
    re.IGNORECASE,
)
_RETROACTIVE_JOKE_RE = re.compile(
    r"\b(?:đó chỉ là câu đùa|nhưng đó là câu đùa|à đùa thôi|chỉ đùa thôi)\b",
    re.IGNORECASE,
)
_TEMP_VISIT_RE = re.compile(
    r"\b(?:chỉ là nơi|đi họp|bay ra họp|công tác|du lịch|ghé thăm|ghé qua|"
    r"họp hai ngày|vài ngày)\b",
    re.IGNORECASE,
)

_ROLE_KEYWORDS_RE = re.compile(
    r"\b(?:engineer|developer|scientist|analyst|manager|designer|researcher|"
    r"architect|consultant|specialist|tester|devops|mlops|backend|frontend|"
    r"fullstack|full-stack|intern|lead|kỹ sư|lập trình viên|giáo viên|"
    r"giảng viên|bác sĩ|kế toán|chuyên viên|nhân viên|kiến trúc sư|"
    r"luật sư|dược sĩ|nghiên cứu viên|quản lý|biên tập viên)\b",
    re.IGNORECASE,
)

_DRINK_KEYWORDS_RE = re.compile(
    r"\b(?:cà phê[^,.;!?]*|trà[^,.;!?]*|matcha[^,.;!?]*|cacao[^,.;!?]*|"
    r"nước ép[^,.;!?]*|sinh tố[^,.;!?]*|sữa[^,.;!?]*)\b",
    re.IGNORECASE,
)

_NON_RESIDENCE_NOUNS = {
    "quán", "nhà", "văn phòng", "công ty", "trường", "phòng", "bàn", "đó", "đây", "đâu",
}

_FIELD_LINE_RE = re.compile(r"^- \*\*([a-z_]+)\*\*\s*(?:\([^)]*\))?:\s*(.+)$")

_LOW_CONFIDENCE_RE = re.compile(
    r"\b(?:có lẽ|hình như|chưa chắc|không chắc|biết đâu|nghe nói|"
    r"tạm thời nghĩ|đang phân vân|đoán là|chắc tầm)\b",
    re.IGNORECASE,
)
_SPECULATIVE_CONFIDENCE_RE = re.compile(
    r"\b(?:đang tính chuyện|đang cân nhắc chuyển|dự định sắp tới|có ý định|sắp tới có thể)\b",
    re.IGNORECASE,
)
_HIGH_CONFIDENCE_RE = re.compile(
    r"\b(?:đính chính|chắc chắn|hiện tại|nhắc lại lần cuối|yêu thích là|"
    r"tên là|tên của mình là|tên mình là|vẫn là|chuyển sang)\b",
    re.IGNORECASE,
)


def score_clause_confidence(clause: str, sentence: str = "") -> float:
    """Estimate epistemic confidence in [0.0, 1.0] for a candidate fact clause (Bonus B1)."""

    combined = f"{sentence} {clause}".casefold()
    if _LOW_CONFIDENCE_RE.search(combined):
        return 0.45
    if _SPECULATIVE_CONFIDENCE_RE.search(combined):
        return 0.55
    if _HIGH_CONFIDENCE_RE.search(clause.casefold()):
        return 0.95
    return 0.85


def retention_score(
    confidence: float,
    elapsed_turns: float,
    reinforcements: int = 0,
    accesses: int = 0,
    half_life_turns: float = 30.0,
    frequency_weight: float = 0.6,
) -> float:
    """Compute controlled Ebbinghaus-style retention score in [0.0, 1.0] (Bonus B2).

    retention = confidence * 2^(-max(0, elapsed_turns) / (half_life_turns * (1 + alpha * (r + 0.5 * a))))
    """

    if half_life_turns <= 0:
        return 0.0
    dt = max(0.0, float(elapsed_turns))
    effective_freq = max(0.0, float(reinforcements) + 0.5 * float(accesses))
    effective_half_life = float(half_life_turns) * (1.0 + float(frequency_weight) * effective_freq)
    return round(float(confidence) * math.pow(2.0, -dt / effective_half_life), 4)


def estimate_tokens(text: str) -> int:
    """Deterministic offline token estimator (~4 characters per token)."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` files, with optional B2 decay metadata."""

    root_dir: Path
    decay_ttl_turns: float | None = None
    decay_min_retention: float = 0.35
    decay_frequency_weight: float = 0.6
    protect_core_identity: bool = True

    def _meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).parent / "profile_meta.json"

    def read_metadata(self, user_id: str) -> dict[str, object]:
        meta_path = self._meta_path_for(user_id)
        if not meta_path.exists():
            return {"turn": 0, "fields": {}}
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"turn": 0, "fields": {}}

    def _write_metadata(self, user_id: str, meta: dict[str, object]) -> None:
        meta_path = self._meta_path_for(user_id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_bytes(json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string.")
        raw = user_id.strip()
        if (
            not raw
            or raw in {".", ".."}
            or ".." in raw
            or any(sep in raw for sep in ("/", "\\", ":", "\x00"))
        ):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if re.fullmatch(r"[a-z0-9_-]{1,64}", raw):
            folder = raw
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "_", raw.casefold()).strip("_") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
            folder = f"{slug[:40]}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (root_resolved / folder / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir: {user_id!r}")
        return self.root_dir / folder / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((content or "").encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if not current or search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> tuple[dict[str, str], list[str]]:
        """Parse structured facts and preserve any custom markdown lines."""

        raw = self.read_text(user_id)
        facts: dict[str, str] = {}
        extra_lines: list[str] = []
        if not raw:
            return facts, extra_lines

        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped == "# User Profile":
                continue
            match = _FIELD_LINE_RE.match(stripped)
            if match:
                facts[match.group(1)] = normalize_text(match.group(2))
            else:
                extra_lines.append(line)
        if extra_lines and not facts:
            facts.update(extract_profile_updates("\n".join(extra_lines)))
        return facts, extra_lines

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        confidences: dict[str, float] | None = None,
        turn: int | None = None,
    ) -> None:
        """Apply extracted fact updates onto `User.md`, tracking confidence and reinforcement metadata."""

        if not updates:
            return
        facts, extra_lines = self.read_facts(user_id)
        meta = self.read_metadata(user_id)
        current_turn = int(turn) if turn is not None else int(meta.get("turn", 0)) + 1
        meta["turn"] = max(int(meta.get("turn", 0)), current_turn)
        field_meta: dict[str, dict[str, object]] = meta.setdefault("fields", {})  # type: ignore[assignment]
        changed = False

        for key, new_val in updates.items():
            clean_val = normalize_text(new_val)
            if not clean_val:
                continue
            conf = float((confidences or {}).get(key, 0.85))
            prev_entry = field_meta.get(key, {})

            if key in _MERGEABLE_FIELDS:
                items_meta: dict[str, dict[str, object]] = dict(prev_entry.get("items", {}))  # type: ignore[arg-type]
                for chunk in re.split(r"\s*(?:,|;|\bvà\b)\s*", clean_val):
                    item_txt = normalize_text(chunk).strip(" .")
                    if not item_txt:
                        continue
                    item_key = item_txt.casefold()
                    if item_key in items_meta:
                        old_item = dict(items_meta[item_key])
                        old_item["reinforcements"] = int(old_item.get("reinforcements", 0)) + 1
                        old_item["updated_turn"] = current_turn
                        old_item["confidence"] = max(float(old_item.get("confidence", conf)), conf)
                        items_meta[item_key] = old_item
                    else:
                        items_meta[item_key] = {
                            "text": item_txt,
                            "confidence": conf,
                            "updated_turn": current_turn,
                            "reinforcements": 0,
                            "accesses": 0,
                        }
                field_meta[key] = {
                    "value": _merge_phrases(facts[key], clean_val) if key in facts else clean_val,
                    "confidence": conf,
                    "updated_turn": current_turn,
                    "reinforcements": int(prev_entry.get("reinforcements", 0)) + (1 if key in facts else 0),
                    "accesses": int(prev_entry.get("accesses", 0)),
                    "items": items_meta,
                }
            else:
                same_val = key in facts and facts[key].casefold() == clean_val.casefold()
                field_meta[key] = {
                    "value": clean_val,
                    "confidence": max(float(prev_entry.get("confidence", conf)), conf) if same_val else conf,
                    "updated_turn": current_turn,
                    "reinforcements": (int(prev_entry.get("reinforcements", 0)) + 1) if same_val else 0,
                    "accesses": int(prev_entry.get("accesses", 0)) if same_val else 0,
                }

            if key in _MERGEABLE_FIELDS and key in facts:
                merged = _merge_phrases(facts[key], clean_val)
                if merged != facts[key]:
                    old_line = _format_field_line(key, facts[key])
                    new_line = _format_field_line(key, merged)
                    if not self.edit_text(user_id, old_line, new_line):
                        facts[key] = merged
                        changed = True
                    else:
                        facts[key] = merged
            elif key in facts:
                if facts[key] != clean_val:
                    old_line = _format_field_line(key, facts[key])
                    new_line = _format_field_line(key, clean_val)
                    if not self.edit_text(user_id, old_line, new_line):
                        facts[key] = clean_val
                        changed = True
                    else:
                        facts[key] = clean_val
            else:
                facts[key] = clean_val
                changed = True

        if changed or not self.path_for(user_id).exists():
            self._rewrite_profile_markdown(user_id, facts, extra_lines)
        self._write_metadata(user_id, meta)

    def _rewrite_profile_markdown(
        self,
        user_id: str,
        facts: dict[str, str],
        extra_lines: list[str],
    ) -> None:
        if not facts and not extra_lines:
            self.write_text(user_id, "")
            return
        lines = ["# User Profile", ""]
        ordered_keys = list(PROFILE_FIELDS.keys()) + [k for k in facts if k not in PROFILE_FIELDS]
        for k in ordered_keys:
            if k in facts and facts[k]:
                lines.append(_format_field_line(k, facts[k]))
        if extra_lines:
            lines.append("")
            lines.extend(extra_lines)
        self.write_text(user_id, "\n".join(lines) + "\n")

    def record_access(self, user_id: str, keys: list[str], turn: int | None = None) -> None:
        """Increment recall access frequency for retrieved facts (Bonus B2)."""

        if not keys or not self._meta_path_for(user_id).exists():
            return
        meta = self.read_metadata(user_id)
        if turn is not None:
            meta["turn"] = max(int(meta.get("turn", 0)), int(turn))
        field_meta: dict[str, dict[str, object]] = meta.get("fields", {})  # type: ignore[assignment]
        updated = False
        for key in keys:
            if key in field_meta:
                entry = dict(field_meta[key])
                entry["accesses"] = int(entry.get("accesses", 0)) + 1
                if "items" in entry and isinstance(entry["items"], dict):
                    for ik, iv in list(entry["items"].items()):
                        iv_copy = dict(iv)
                        iv_copy["accesses"] = int(iv_copy.get("accesses", 0)) + 1
                        entry["items"][ik] = iv_copy
                field_meta[key] = entry
                updated = True
        if updated:
            self._write_metadata(user_id, meta)

    def apply_decay(
        self,
        user_id: str,
        current_turn: int | None = None,
        half_life_turns: float | None = None,
        min_retention: float | None = None,
    ) -> list[str]:
        """Prune unreinforced stale facts whose retention drops below threshold (Bonus B2)."""

        ttl = half_life_turns if half_life_turns is not None else self.decay_ttl_turns
        if ttl is None:
            return []
        threshold = min_retention if min_retention is not None else self.decay_min_retention
        facts, extra_lines = self.read_facts(user_id)
        if not facts:
            return []

        meta = self.read_metadata(user_id)
        now_turn = int(current_turn) if current_turn is not None else int(meta.get("turn", 0))
        meta["turn"] = max(int(meta.get("turn", 0)), now_turn)
        field_meta: dict[str, dict[str, object]] = meta.get("fields", {})  # type: ignore[assignment]

        pruned: list[str] = []
        changed = False

        for key in list(facts.keys()):
            if self.protect_core_identity and key == "name":
                continue
            entry = field_meta.get(key)
            if not entry:
                continue

            if key in _MERGEABLE_FIELDS and isinstance(entry.get("items"), dict):
                items_dict: dict[str, dict[str, object]] = entry["items"]  # type: ignore[assignment]
                surviving_texts: list[str] = []
                for ik in list(items_dict.keys()):
                    item_info = items_dict[ik]
                    elapsed = now_turn - int(item_info.get("updated_turn", 0))
                    score = retention_score(
                        confidence=float(item_info.get("confidence", 0.85)),
                        elapsed_turns=elapsed,
                        reinforcements=int(item_info.get("reinforcements", 0)),
                        accesses=int(item_info.get("accesses", int(entry.get("accesses", 0)))),
                        half_life_turns=float(ttl),
                        frequency_weight=self.decay_frequency_weight,
                    )
                    if score < threshold:
                        pruned.append(f"{key}:{item_info.get('text', ik)}")
                        del items_dict[ik]
                        changed = True
                    else:
                        surviving_texts.append(str(item_info.get("text", ik)))
                if surviving_texts:
                    new_merged = ", ".join(surviving_texts)
                    if new_merged != facts[key]:
                        facts[key] = new_merged
                        entry["value"] = new_merged
                        changed = True
                else:
                    del facts[key]
                    field_meta.pop(key, None)
                    changed = True
                continue

            elapsed = now_turn - int(entry.get("updated_turn", 0))
            score = retention_score(
                confidence=float(entry.get("confidence", 0.85)),
                elapsed_turns=elapsed,
                reinforcements=int(entry.get("reinforcements", 0)),
                accesses=int(entry.get("accesses", 0)),
                half_life_turns=float(ttl),
                frequency_weight=self.decay_frequency_weight,
            )
            if score < threshold:
                pruned.append(key)
                del facts[key]
                field_meta.pop(key, None)
                changed = True

        if changed:
            self._rewrite_profile_markdown(user_id, facts, extra_lines)
        self._write_metadata(user_id, meta)
        return pruned


def _format_field_line(key: str, value: str) -> str:
    label = PROFILE_FIELDS.get(key)
    if label:
        return f"- **{key}** ({label}): {value}"
    return f"- **{key}**: {value}"


def _merge_phrases(existing: str, incoming: str) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"\s*(?:,|;|\bvà\b)\s*", f"{existing}; {incoming}"):
        cleaned = normalize_text(chunk).strip(" .")
        if not cleaned:
            continue
        norm_key = cleaned.casefold()
        if norm_key not in seen:
            seen.add(norm_key)
            parts.append(cleaned)
    return ", ".join(parts)


def _clean_value(value: str) -> str:
    cleaned = normalize_text(value).strip(" ,.;:!?\"'")
    cleaned = re.sub(
        r"\s+(?:nhé|nha|ạ|nhỉ|luôn|giúp mình|cho mình|nữa|như cũ|không đổi)\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" ,.;:!?\"'")


def _is_question_sentence(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s or s.endswith("?"):
        return True
    low = s.casefold()
    if _QUESTION_HEAD_RE.search(low) or _QUESTION_TAIL_RE.search(low):
        return True
    return False


def _extract_location_from_clause(clause: str) -> str | None:
    low = clause.casefold()
    if _TEMP_VISIT_RE.search(low):
        return None

    # Pattern "từ <cũ> sang <mới>" (e.g. "nơi ở đã cập nhật từ Huế sang Đà Nẵng")
    m_trans = re.search(
        r"(?i:nơi ở|chuyển)[^.!?]*?\b(?i:từ)\s+.+?\s+(?i:sang)\s+(?i:sống\s+ở\s+|ở\s+)?([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*){0,3})",
        clause,
    )
    if m_trans:
        return _clean_value(m_trans.group(1))

    # Explicit "nơi ở hiện tại là <X>"
    m_explicit = re.search(
        r"\b(?i:nơi ở(?:\s+hiện tại|\s+mới)?\s+(?:của\s+(?:mình|tôi|em|anh|chị)\s+)?là)\s+([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*){0,3})",
        clause,
    )
    if m_explicit:
        return _clean_value(m_explicit.group(1))

    # Residence / relocation verbs followed by a capitalized place or known location
    m_verb = re.search(
        r"(?i:(?:mình|tôi|em|anh|chị|hiện|giờ|nay)\s+(?:hiện\s+|vẫn\s+|đang\s+)*(?:sinh sống\s+ở|sống\s+ở|sống\s+tại|cư trú\s+ở|định cư\s+ở|làm việc\s+ở|ở)|"
        r"chuyển\s+(?:sang|vào|ra|đến|tới)\s+(?:sống\s+ở\s+|ở\s+)?)\s*"
        r"([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.]*){0,3})",
        clause,
    )
    if m_verb:
        candidate = _clean_value(m_verb.group(1))
        # Trim trailing temporal/purpose phrases if capitalized words aren't present
        known = find_known_locations(candidate)
        if known:
            return known[0][0]
        first_word = candidate.split()[0].casefold() if candidate else ""
        if first_word not in _NON_RESIDENCE_NOUNS:
            return candidate

    # Fallback: known location directly after residence cue (handles case variations)
    if re.search(
        r"\b(?:mình|tôi|em|anh|chị|hiện|giờ|nay|vẫn|đang|sống|nơi ở|chuyển sang)\b.*\b(?:ở|tại|sang|vào|ra)\b",
        low,
    ):
        known = find_known_locations(clause)
        if known:
            return known[-1][0]

    return None


def _extract_profession_from_clause(clause: str) -> str | None:
    low = clause.casefold()
    if re.search(r"\bhay là\s+chuyển sang\b", low):
        return None

    # 1. "nghề (nghiệp) (hiện tại/của mình) (vẫn) là <role>"
    m_explicit = re.search(
        r"\bnghề(?:\s+nghiệp)?(?:\s+hiện tại|\s+mới|\s+của\s+(?:mình|tôi|em|anh|chị))?\s*(?:thì\s+)?(?:vẫn\s+)?là\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_explicit:
        val = _clean_profession(m_explicit.group(1))
        if val:
            return val

    # 2. Shorthand "nghề MLOps engineer" (after colon or start of clause)
    m_short = re.search(
        r"(?:^|:\s*)\bnghề\s+([A-Za-zÀ-ỹĐđ][\wÀ-ỹĐđ+/-]*(?:\s+[\wÀ-ỹĐđ+/-]+){0,3})",
        clause,
        re.IGNORECASE,
    )
    if m_short:
        candidate = _clean_profession(m_short.group(1))
        if candidate and _ROLE_KEYWORDS_RE.search(candidate):
            return candidate

    # 3. "chuyển sang (làm) <role>"
    m_switch = re.search(
        r"\b(?:giờ\s+|hiện\s+|nay\s+|đã\s+)?chuyển\s+sang\s+(?:làm\s+)?([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_switch:
        candidate = m_switch.group(1).strip()
        if not re.match(r"^(?:sống\s+ở|ở\s+)\b", candidate, re.IGNORECASE) and not find_known_locations(candidate):
            val = _clean_profession(candidate)
            if val and _ROLE_KEYWORDS_RE.search(val):
                return val

    # 4. "(mình/tôi/... hoặc mệnh đề nối 'và') (đang/vẫn) làm <role>"
    m_work = re.search(
        r"\b(?:mình|tôi|em|anh|chị|tớ|hiện|và)\s+(?:hiện\s+|vẫn\s+|đang\s+)*(?:làm|là)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_work:
        candidate = m_work.group(1).strip()
        if not re.match(r"^(?:việc|sạch|bài|lab|thêm|đúng|sai)\b", candidate, re.IGNORECASE):
            val = _clean_profession(candidate)
            if val and _ROLE_KEYWORDS_RE.search(val):
                return val

    return None


def _clean_profession(raw: str) -> str:
    val = normalize_text(raw)
    val = re.split(
        r"\s+(?:cho\s+|tại\s+|ở\s+|để\s+|với\s+|nhé\b|nữa\b|như cũ\b)",
        val,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return _clean_value(val)


def _extract_name_from_clause(clause: str) -> str | None:
    patterns = (
        r"\b(?i:mình|tôi|em|anh|chị|tớ)\s+(?i:tên)\s+(?i:là\s+)?([^\s,.;!?]+(?:\s+[^\s,.;!?]+){0,3}?)(?=\s+(?i:và|nhưng|chứ|hiện|đang|ở|sống|làm|thích|muốn)\b|[,.;!?]|$)",
        r"\b(?i:tên\s+(?:của\s+)?(?:mình|tôi|em|anh|chị|tớ)\s+là)\s+([^\s,.;!?]+(?:\s+[^\s,.;!?]+){0,3}?)(?=\s+(?i:và|nhưng|chứ|hiện|đang|ở|sống|làm|thích|muốn)\b|[,.;!?]|$)",
        r"(?:^|:\s*)\b(?i:tên)\s+([A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỸĐ0-9][\wÀ-ỹĐđ0-9]*){0,3})(?=[,.;!?]|$)",
    )
    for pat in patterns:
        match = re.search(pat, clause)
        if match:
            candidate = _clean_value(match.group(1))
            if candidate and candidate.casefold() not in {"gì", "ai", "nào", "sao", "mình", "bạn"}:
                return candidate
    return None


def _extract_style_from_clause(clause: str) -> str | None:
    patterns = (
        r"\b(?:muốn\s+bạn\s+trả\s+lời|hãy\s+trả\s+lời|giữ\s+câu\s+trả\s+lời|"
        r"muốn\s+câu\s+trả\s+lời(?:\s+theo\s+dạng)?\s+(?!còn\b|quá\b)|trả\s+lời\s+theo\s+dạng|"
        r"(?:vẫn\s+)?muốn\s+style\s+trả\s+lời)\s*(.+)",
        r"\bstyle\s+trả\s+lời(?:\s+mong\s+muốn|\s+mình\s+thích|\s+cũng\s+vẫn\s+giữ\s+nguyên)?\s*(?::|là)\s*(.+)",
    )
    for pat in patterns:
        match = re.search(pat, clause, re.IGNORECASE)
        if match:
            val = normalize_text(match.group(1))
            val = re.split(
                r"\s+(?:khi\s+nói\s+về|khi\s+có\s+thể|như\s+mình\s+từng\s+nhắc|hơn\s+là\s+tóm\s+tắt)",
                val,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            cleaned = _clean_value(val)
            if cleaned and len(cleaned) >= 3:
                return cleaned
    return None


def _extract_drink_from_clause(clause: str) -> str | None:
    m_exp = re.search(
        r"\bđồ uống\s+yêu thích(?:\s+của\s+(?:mình|tôi|em|anh|chị))?\s+là\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_exp:
        return _clean_value(m_exp.group(1))

    m_verb = re.search(
        r"\b(?:mình|tôi|em|anh|chị)\s+(?:vẫn\s+|thường\s+|hay\s+)?(?:thích\s+uống|uống)\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_verb:
        candidate = _clean_value(m_verb.group(1))
        if _DRINK_KEYWORDS_RE.search(candidate):
            return candidate

    if re.search(r"\b(?:mình|tôi)\s+(?:vẫn\s+)?thích\b", clause, re.IGNORECASE):
        m_drink = _DRINK_KEYWORDS_RE.search(clause)
        if m_drink:
            return _clean_value(m_drink.group(0))

    return None


def _extract_food_from_clause(clause: str) -> str | None:
    m_exp = re.search(
        r"\bmón(?:\s+ăn)?\s+(?:yêu thích|ruột)(?:\s+của\s+(?:mình|tôi|em|anh|chị))?\s+là\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_exp:
        return _clean_value(m_exp.group(1))

    m_eat = re.search(
        r"\b(?:mình|tôi|em|anh|chị)\s+thích\s+ăn\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_eat:
        return _clean_value(m_eat.group(1))
    return None


def _extract_pet_from_clause(clause: str) -> str | None:
    m_pet = re.search(
        r"\b(?:mình|tôi|em|anh|chị)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_pet:
        val = re.split(r"\s+vì\s+", m_pet.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        return _clean_value(val)

    m_exp = re.search(
        r"\bthú cưng(?:\s+của\s+(?:mình|tôi|em|anh|chị))?\s+là\s+([^,.;!?]+)",
        clause,
        re.IGNORECASE,
    )
    if m_exp:
        return _clean_value(m_exp.group(1))
    return None


def _extract_interests_from_clause(clause: str) -> str | None:
    patterns = (
        r"\b(?:mình|tôi|em|anh|chị)\s+(?:đang\s+)?quan tâm(?:\s+nhiều)?\s+(?:đến|tới|về)\s+(.+)",
        r"\b(?:mình|tôi|em|anh|chị)\s+đang\s+(?:học\s+thêm\s+về|ôn\s+lại)\s+(.+)",
        r"(?<!cách\s)(?<!điều\s)\b(?:dài hạn:\s*)?(?:mình|tôi|em|anh|chị)\s+(?:vẫn\s+)?thích\s+(?!hơn\b|so\s+sánh\b|kiểu\b|cách\b|các\s+câu\b)(.+)",
    )
    for pat in patterns:
        match = re.search(pat, clause, re.IGNORECASE)
        if not match:
            continue
        raw = normalize_text(match.group(1))
        if re.match(
            r"^(?:cách\s+|kiểu\s+|tin\s+này|markdown\b|chạy\s+bộ|nghe\s+lo-fi)",
            raw,
            re.IGNORECASE,
        ):
            continue
        items: list[str] = []
        for token in re.split(r"\s*(?:,|\bvà\b)\s*", raw):
            cleaned = _clean_value(token)
            if not cleaned:
                continue
            if _DRINK_KEYWORDS_RE.fullmatch(cleaned):
                continue
            if re.search(r"\b(?:đồ uống|món ăn)\b", cleaned, re.IGNORECASE):
                continue
            if re.match(r"^(?:cách\s+giải\s+thích|cách\s+trình\s+bày|uống\s+|ăn\s+)", cleaned, re.IGNORECASE):
                continue
            items.append(cleaned)
        if items:
            return ", ".join(items)
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts together with their confidence scores in [0.0, 1.0] (Bonus B1)."""

    scored_updates: dict[str, tuple[str, float]] = {}
    if not message or not message.strip():
        return scored_updates

    def _put(field_key: str, val: str, conf: float) -> None:
        if field_key in _MERGEABLE_FIELDS and field_key in scored_updates:
            prev_val, prev_conf = scored_updates[field_key]
            scored_updates[field_key] = (_merge_phrases(prev_val, val), max(prev_conf, conf))
        elif field_key in scored_updates:
            _, prev_conf = scored_updates[field_key]
            # Higher or equal confidence (or normal sequential correction >= 0.7) updates the slot
            if conf >= prev_conf or conf >= 0.7:
                scored_updates[field_key] = (val, conf)
        else:
            scored_updates[field_key] = (val, conf)

    for sentence in split_sentences(message):
        if _is_question_sentence(sentence):
            continue

        sent_low = sentence.casefold()
        if sent_low.startswith("nếu ") and re.search(r"\b(?:đừng|không phải|ví dụ cũ|thông tin cũ|nghề cũ)\b", sent_low):
            continue
        if _RETROACTIVE_JOKE_RE.search(sent_low):
            continue

        clauses = [normalize_text(c) for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
        pending_style_items: list[tuple[str, float]] = []
        pending_interest_items: list[tuple[str, float]] = []

        if not _NEGATED_OR_RETRACTED_RE.search(sent_low) and not _JOKE_CLAUSE_RE.search(sent_low):
            sent_conf = score_clause_confidence(sentence, sentence)
            style_val = _extract_style_from_clause(sentence)
            if style_val:
                pending_style_items.append((style_val, sent_conf))
            interest_val = _extract_interests_from_clause(sentence)
            if interest_val:
                pending_interest_items.append((interest_val, sent_conf))

        for clause in clauses:
            c_low = clause.casefold()
            if _JOKE_CLAUSE_RE.search(c_low) or _NEGATED_OR_RETRACTED_RE.search(c_low):
                continue

            c_conf = score_clause_confidence(clause, sentence)

            name_val = _extract_name_from_clause(clause)
            if name_val:
                _put("name", name_val, c_conf)

            loc_val = _extract_location_from_clause(clause)
            if loc_val:
                _put("location", loc_val, c_conf)

            prof_val = _extract_profession_from_clause(clause)
            if prof_val:
                _put("profession", prof_val, c_conf)

            drink_val = _extract_drink_from_clause(clause)
            if drink_val:
                _put("favorite_drink", drink_val, c_conf)

            food_val = _extract_food_from_clause(clause)
            if food_val:
                _put("favorite_food", food_val, c_conf)

            pet_val = _extract_pet_from_clause(clause)
            if pet_val:
                _put("pet", pet_val, c_conf)

            if not pending_style_items:
                style_c = _extract_style_from_clause(clause)
                if style_c:
                    pending_style_items.append((style_c, c_conf))

            if not pending_interest_items:
                int_c = _extract_interests_from_clause(clause)
                if int_c:
                    pending_interest_items.append((int_c, c_conf))

        for st_item, st_conf in pending_style_items:
            _put("response_style", st_item, st_conf)
        for in_item, in_conf in pending_interest_items:
            _put("interests", in_item, in_conf)

    return scored_updates


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Convert raw user text into stable profile facts, optionally filtered by `min_confidence`."""

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: val
        for key, (val, conf) in scored.items()
        if conf >= float(min_confidence)
    }


def accumulate_facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    """Derive current session facts sequentially from user messages in a single thread."""

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "user":
            continue
        updates = extract_profile_updates(str(msg.get("content", "")))
        for key, val in updates.items():
            if key in _MERGEABLE_FIELDS and key in facts:
                facts[key] = _merge_phrases(facts[key], val)
            else:
                facts[key] = val
    return facts


def is_recall_query(message: str) -> bool:
    """Return True if the user message asks a question or requests recalling stored facts."""

    norm_msg = normalize_text(message)
    if not norm_msg:
        return False
    low = norm_msg.casefold()
    if "?" in norm_msg:
        return True
    if re.search(
        r"\b(?:nhắc lại|tóm tắt ngắn về mình|tóm tắt về mình|mô tả ngắn gọn mình|"
        r"cho mình hỏi|mình tên gì|làm nghề gì|đang ở đâu|yêu thích của mình là gì|"
        r"nuôi con gì|kiểu trả lời như thế nào|style trả lời mình thích)\b",
        low,
    ):
        return True
    return any(_is_question_sentence(s) for s in split_sentences(norm_msg))


def build_recall_answer(
    message: str,
    facts: dict[str, str],
    summary: str = "",
    empty_fallback: str = "Mình chưa có thông tin này trong phiên hội thoại hiện tại.",
) -> str | None:
    """If `message` is a recall query, synthesize a concise deterministic answer from `facts`."""

    if not is_recall_query(message):
        return None

    low = normalize_text(message).casefold()
    requested: list[str] = []

    field_triggers = (
        ("name", r"\b(?:tên\b|là ai\b)"),
        ("location", r"\b(?:ở đâu|nơi ở|đang sống|còn ở\b)"),
        ("profession", r"\b(?:nghề|làm gì|công việc)"),
        ("response_style", r"\b(?:style|kiểu trả lời|cách trả lời)"),
        ("interests", r"\b(?:quan tâm|sở thích|mối quan tâm)"),
        ("favorite_drink", r"\b(?:đồ uống|thức uống|uống gì)"),
        ("favorite_food", r"\b(?:món ăn|món yêu thích|ăn gì)"),
        ("pet", r"\b(?:nuôi con gì|nuôi gì|thú cưng|con gì)"),
    )
    for key, pattern in field_triggers:
        if re.search(pattern, low):
            requested.append(key)

    for custom_key in facts:
        if custom_key not in PROFILE_FIELDS and custom_key.replace("_", " ").casefold() in low:
            requested.append(custom_key)

    # Broad summary request (e.g. "mô tả ngắn gọn mình là ai")
    if not requested and re.search(r"\b(?:tóm tắt|mô tả|về mình|là ai)\b", low):
        requested = list(facts.keys())

    # If the user asked a yes/no question about a specific location (e.g. "Mình có sống ở Đà Nẵng không?")
    if "location" not in requested and find_known_locations(message) and re.search(r"\b(?:sống ở|ở)\b", low):
        requested.append("location")

    matched_items: list[tuple[str, str]] = []
    target_keys = requested if requested else list(facts.keys())
    for key in target_keys:
        val = facts.get(key)
        if val:
            label = PROFILE_FIELDS.get(key, key)
            matched_items.append((label, val))

    if not matched_items and summary:
        # Check compact summary facts if any
        sum_facts, _ = _parse_existing_summary(summary)
        for key in target_keys:
            label = PROFILE_FIELDS.get(key, key)
            if label in sum_facts:
                matched_items.append((label, sum_facts[label]))

    if not matched_items:
        return empty_fallback

    style_pref = facts.get("response_style", "").casefold()
    if "bullet" in style_pref or len(matched_items) >= 3:
        return "\n".join(f"- {label}: {val}." for label, val in matched_items)
    return "; ".join(f"{label}: {val}" for label, val in matched_items) + "."


_SUMMARY_FACT_PREFIX = "Thông tin chính:"
_SUMMARY_HIST_PREFIX = "Lược sử:"


def _parse_existing_summary(summary_text: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    snippets: list[str] = []
    if not summary_text:
        return facts, snippets

    for line in summary_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(_SUMMARY_FACT_PREFIX):
            body = stripped[len(_SUMMARY_FACT_PREFIX) :].strip()
            for item in body.split(";"):
                if ":" in item:
                    k, v = item.split(":", 1)
                    k_clean = k.strip()
                    v_clean = normalize_text(v)
                    if k_clean and v_clean:
                        facts[k_clean] = v_clean
        elif stripped.startswith("- "):
            snippets.append(stripped[2:].strip())
        elif stripped and stripped != _SUMMARY_HIST_PREFIX:
            snippets.append(stripped)
    return facts, snippets


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded compact summary of older messages while preserving stable facts."""

    if not messages:
        return ""

    facts: dict[str, str] = {}
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            prev_facts, prev_snippets = _parse_existing_summary(str(msg.get("content", "")))
            facts.update(prev_facts)
            for s in prev_snippets:
                key = s.casefold()
                if key not in seen_snippets:
                    seen_snippets.add(key)
                    snippets.append(s)
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for k, v in extracted.items():
                label = PROFILE_FIELDS.get(k, k)
                if k in _MERGEABLE_FIELDS and label in facts:
                    facts[label] = _merge_phrases(facts[label], v)
                else:
                    facts[label] = v

        # Skip generic short assistant acks to keep summary focused
        if role == "assistant" and len(content) < 40:
            continue

        short = content[:96].rstrip() + ("..." if len(content) > 96 else "")
        entry = f"{role}: {short}"
        key = entry.casefold()
        if key not in seen_snippets:
            seen_snippets.add(key)
            snippets.append(entry)

    kept_snippets = snippets[-max(1, max_items) :] if snippets else []
    lines: list[str] = []
    if facts:
        fact_str = "; ".join(f"{k}: {v}" for k, v in facts.items())
        lines.append(f"{_SUMMARY_FACT_PREFIX} {fact_str}")
    if kept_snippets:
        lines.append(_SUMMARY_HIST_PREFIX)
        for item in kept_snippets:
            lines.append(f"- {item}")

    if not lines:
        fallback = normalize_text(str(messages[-1].get("content", "")))[:96]
        return fallback
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages verbatim and summarizing older history."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    @staticmethod
    def _estimate_state_tokens(summary: str, messages: list[dict[str, str]]) -> int:
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        summary: str = str(thread_state["summary"])

        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        total_tokens = self._estimate_state_tokens(summary, messages)

        if total_tokens > self.threshold_tokens and len(messages) > keep:
            older = messages[:-keep] if keep > 0 else list(messages)
            recent = messages[-keep:] if keep > 0 else []
            if older:
                to_summarize: list[dict[str, str]] = []
                if summary.strip():
                    to_summarize.append({"role": "summary", "content": summary})
                to_summarize.extend(older)
                thread_state["summary"] = summarize_messages(to_summarize)
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        messages = [dict(m) for m in thread_state["messages"]]  # type: ignore[index]
        return {
            "messages": messages,
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
