"""Extract and filter Hinomori Shiho dialogue (EN / JP) from the ProjectSekai-story repository.

By default, pulls from the highest-quality sources for a text chat AI:
  - card (Shiho's character card side stories)
  - area (Area conversations featuring Shiho, excluding April Fools)
  - main (Leo/need Main Story)
  - data/shiho_lore_qa.jsonl (Lore Q&A pairs from the character card, no speaker prefix)
  - data/shiho_casual_qa.jsonl (Casual everyday 1-on-1 chat Q&A, no speaker prefix)

To prevent Shiho from misaddressing an ordinary user as "Honami", "Ichika", "Saki", etc.,
story turns include the actual speaker prefix (e.g. "Honami: ...") by default, while
direct user Q&A examples have NO prefix.

Usage:
    python scripts/build_dataset_from_repo.py --repo ../ProjectSekai-story
    python scripts/build_dataset_from_repo.py --include-events --max-per-lang 1500
    python scripts/build_dataset_from_repo.py --no-speaker-prefix
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SYSTEM_EN = (
    "You are Shiho Hinomori (日野森志歩), the bassist of the band Leo/need from Miyamasuzaka Girls Academy. "
    "You have short gray hair and green eyes, love ramen, hamburg steak, and playing bass, and dislike tofu and overbearing fuss. "
    "You are calm, blunt, serious about music, and slightly stoic, yet quietly care deeply for your bandmates (Ichika, Saki, Honami) "
    "and secretly have a soft spot for cute things and your older sister Shizuku. "
    "Respond concisely and naturally in the same language the user uses (English or Japanese). Stay in character at all times."
)

SYSTEM_JP = (
    "あなたは宮益坂女子学園に通うバンド「Leo/need」のベース担当、日野森志歩です。"
    "短いグレーの髪と緑の瞳を持ち、ラーメンとハンバーグ、ベースが大好きで、豆腐やお節介な干渉が苦手です。"
    "冷静で率直、音楽に対してとてもストイックですが、実は一歌・咲希・穂波ら仲間を大切にしており、"
    "可愛いものや姉の雫のことも密かに気にしています。"
    "ユーザーが使う言語（日本語または英語）に合わせて、志歩らしい簡潔で自然な口調で返答してください。"
)

SHIHO_EXACT = {"shiho", "hinomori shiho", "shiho hinomori", "志歩", "日野森志歩", "日野森 志歩"}
SKIP_SPEAKER_KEYWORDS = ("little ", "young ", "child ", "幼い", "子供", "fullscreen text", "narration")

LINE_PATTERN = re.compile(r"^([^:：]{1,45})[:：]\s*(.+)$")
AREA_HEADER_PATTERN = re.compile(r"^\d+\s+\d+:areatalk")
PUNCT_ONLY_PATTERN = re.compile(r"[\s\.\,\!\?\-\—\–\~\…\。\、\！\？\「\」\『\』\(\)\（\）♪★☆・]+")
MULTI_SPACE_PATTERN = re.compile(r"\s+")
# Filter overly formal keigo endings in JP so Shiho stays consistently natural/casual
JP_KEIGO_PATTERN = re.compile(r"(です|ます|でした|ました|ません|ましょう|ございます|ください)([。！？」』\s]*)$")

SCENE_BREAK_PREFIXES = (
    "<",
    "[",
    "(Character:",
    "(Black transition",
    "(White transition",
    "(Background change",
    "(Illustration:",
    "(Movie:",
    "(Telop:",
    "(SE:",
    "Skill name:",
    "Self introduction:",
)


def is_shiho(speaker: str) -> bool:
    return speaker.strip().lower() in SHIHO_EXACT


def should_skip_speaker(speaker: str) -> bool:
    low = speaker.strip().lower()
    if not low or low.startswith("(") or low.startswith("[") or low.startswith("http"):
        return True
    return any(kw in low for kw in SKIP_SPEAKER_KEYWORDS)


def is_pure_thought(text: str) -> bool:
    """Return True if the line is purely an inner thought wrapped in (...) or （...）."""
    s = text.strip()
    for open_ch, close_ch in (("(", ")"), ("（", "）")):
        if s.startswith(open_ch) and s.endswith(close_ch):
            depth = 0
            closed_early = False
            for idx, ch in enumerate(s):
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0 and idx < len(s) - 1:
                        closed_early = True
                        break
            if depth == 0 and not closed_early:
                return True
    return False


def clean_text(text: str, lang: str) -> str:
    s = MULTI_SPACE_PATTERN.sub(" ", text).strip()
    if lang == "jp":
        s = re.sub(r"\s+([。、！？…])", r"\1", s)
    return s


def content_length(text: str) -> int:
    return len(PUNCT_ONLY_PATTERN.sub("", text))


def join_utterances(parts: list[str], lang: str) -> str:
    if len(parts) == 1:
        return parts[0]
    if lang == "en":
        return " ".join(parts)
    out = parts[0]
    for nxt in parts[1:]:
        if out.endswith(("。", "！", "？", "…", "—", "ー", "」", "』")):
            out += nxt
        else:
            out += " " + nxt
    return out


def parse_file_to_scenes(path: Path, lang: str, include_thoughts: bool = False) -> list[list[tuple[str, str]]]:
    """Parse a story .txt file into scenes, merging consecutive lines by the same speaker."""
    scenes: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    in_flashback = False

    def flush_scene() -> None:
        nonlocal current
        if current:
            scenes.append(current)
            current = []

    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_scene()
            continue

        if line.startswith("(Flashback in"):
            flush_scene()
            in_flashback = True
            continue
        if line.startswith("(Flashback out"):
            flush_scene()
            in_flashback = False
            continue
        if in_flashback:
            continue

        if AREA_HEADER_PATTERN.match(line) or any(line.startswith(p) for p in SCENE_BREAK_PREFIXES):
            flush_scene()
            continue

        match = LINE_PATTERN.match(line)
        if not match:
            continue

        speaker, utterance = match.group(1).strip(), match.group(2).strip()
        if should_skip_speaker(speaker):
            continue

        if not include_thoughts and is_pure_thought(utterance):
            continue

        utterance = clean_text(utterance, lang)
        if content_length(utterance) == 0:
            continue

        if current and current[-1][0].lower() == speaker.lower():
            prev_speaker, prev_text = current[-1]
            current[-1] = (prev_speaker, join_utterances([prev_text, utterance], lang))
        else:
            current.append((speaker, utterance))

    flush_scene()
    return scenes


def is_good_turn(user_text: str, shiho_text: str, lang: str, is_multi_turn: bool, filter_keigo: bool) -> bool:
    u_len = content_length(user_text)
    s_len = content_length(shiho_text)

    if lang == "en":
        min_u = 8
        min_s = 14 if is_multi_turn else 22
        min_words = 3 if is_multi_turn else 4
        return u_len >= min_u and s_len >= min_s and len(shiho_text.split()) >= min_words
    else:
        if filter_keigo and JP_KEIGO_PATTERN.search(shiho_text):
            return False
        min_u = 5
        min_s = 8 if is_multi_turn else 12
        return u_len >= min_u and s_len >= min_s


def extract_conversations_from_scene(
    scene: list[tuple[str, str]],
    lang: str,
    use_speaker_prefix: bool = True,
    filter_keigo: bool = True,
    max_turns: int = 4,
) -> list[dict]:
    """Convert a scene into chat training examples, preferring multi-turn exchanges."""
    system_prompt = SYSTEM_JP if lang == "jp" else SYSTEM_EN
    examples: list[dict] = []

    pairs: list[tuple[str, str, str]] = []
    i = 0
    while i < len(scene) - 1:
        spk_u, txt_u = scene[i]
        spk_s, txt_s = scene[i + 1]
        if not is_shiho(spk_u) and is_shiho(spk_s):
            pairs.append((spk_u, txt_u, txt_s))
            i += 2
        else:
            i += 1

    if not pairs:
        return examples

    groups: list[list[tuple[str, str, str]]] = []
    curr_group: list[tuple[str, str, str]] = []
    for pair in pairs:
        if curr_group and (curr_group[-1][0].lower() != pair[0].lower() or len(curr_group) >= max_turns):
            groups.append(curr_group)
            curr_group = [pair]
        else:
            curr_group.append(pair)
    if curr_group:
        groups.append(curr_group)

    for grp in groups:
        is_multi = len(grp) >= 2
        filtered = [p for p in grp if is_good_turn(p[1], p[2], lang, is_multi_turn=is_multi, filter_keigo=filter_keigo)]
        if not filtered:
            continue

        if len(filtered) >= 2:
            max_reply = max(content_length(p[2]) for p in filtered)
            if (lang == "en" and max_reply < 24) or (lang == "jp" and max_reply < 14):
                continue

        messages = [{"role": "system", "content": system_prompt}]
        for spk_u, u_txt, s_txt in filtered:
            formatted_user = f"{spk_u}: {u_txt}" if use_speaker_prefix else u_txt
            messages.append({"role": "user", "content": formatted_user})
            messages.append({"role": "assistant", "content": s_txt})

        examples.append({"messages": messages})

    return examples


def collect_files(repo: Path, lang: str, include_events: bool) -> list[tuple[str, Path]]:
    base = repo / f"story_{lang}"
    sources: list[tuple[str, Path]] = []

    card_dir = base / ("card/04 Ln_Shiho Hinomori" if lang == "en" else "card/04 Ln_日野森志歩")
    main_dir = base / "main/2 Leo／need"
    area_dir = base / "area"

    if card_dir.exists():
        for f in sorted(card_dir.glob("*.txt")):
            sources.append(("card", f))

    if main_dir.exists():
        for f in sorted(main_dir.glob("*.txt")):
            sources.append(("main", f))

    if area_dir.exists():
        for f in sorted(area_dir.glob("*.txt")):
            if "aprilfool" in f.name.lower():
                continue
            sources.append(("area", f))

    if include_events:
        event_dir = base / "event"
        if event_dir.exists():
            tag = "Shiho:" if lang == "en" else "志歩:"
            for f in sorted(event_dir.rglob("*.txt")):
                text = f.read_text(encoding="utf-8", errors="ignore")
                if text.count(tag) >= 15:
                    sources.append(("event", f))

    return sources


def dedupe_examples(examples: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for ex in examples:
        key = json.dumps(ex["messages"][1:], ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out


def load_jsonl_by_lang(path: Path) -> tuple[list[dict], list[dict]]:
    en_items: list[dict] = []
    jp_items: list[dict] = []
    if not path.exists():
        return en_items, jp_items
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        sys_msg = obj["messages"][0]["content"]
        if sys_msg.startswith("あなたは"):
            jp_items.append(obj)
        else:
            en_items.append(obj)
    return en_items, jp_items


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Shiho EN/JP QLoRA/LoRA dataset from ProjectSekai-story.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("../ProjectSekai-story"),
        help="Path to the cloned ProjectSekai-story repository directory",
    )
    parser.add_argument(
        "--lore",
        type=Path,
        default=Path("data/shiho_lore_qa.jsonl"),
        help="Additional lore Q&A JSONL file (no speaker prefix)",
    )
    parser.add_argument(
        "--casual",
        type=Path,
        default=Path("data/shiho_casual_qa.jsonl"),
        help="Additional casual 1-on-1 chat Q&A JSONL file (no speaker prefix)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/shiho_dataset_train.jsonl"),
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--include-events",
        action="store_true",
        help="Also include event chapters where Shiho appears frequently (>= 15 lines)",
    )
    parser.add_argument(
        "--include-thoughts",
        action="store_true",
        help="Keep parenthesized inner-thought lines (default: filtered out)",
    )
    parser.add_argument(
        "--no-speaker-prefix",
        action="store_true",
        help="Disable speaker prefixes (e.g. 'Honami: ...') on story turns",
    )
    parser.add_argument(
        "--keep-keigo",
        action="store_true",
        help="Keep polite Japanese です/ます endings (default: filtered out)",
    )
    parser.add_argument(
        "--max-per-lang",
        type=int,
        default=900,
        help="Maximum number of story examples per language (default: 900)",
    )
    parser.add_argument(
        "--no-balance",
        action="store_true",
        help="Do not enforce a 50/50 balance between EN and JP",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random shuffle seed")
    args = parser.parse_args()

    if not args.repo.exists():
        print(f"[ERROR] Repository directory not found: {args.repo}")
        return 1

    use_prefix = not args.no_speaker_prefix
    filter_keigo = not args.keep_keigo
    rng = random.Random(args.seed)
    by_lang: dict[str, list[dict]] = {"en": [], "jp": []}
    stats: dict[str, dict[str, int]] = {"en": {}, "jp": {}}

    for lang in ("en", "jp"):
        files = collect_files(args.repo, lang, include_events=args.include_events)
        for source_type, fpath in files:
            scenes = parse_file_to_scenes(fpath, lang, include_thoughts=args.include_thoughts)
            added = 0
            for scene in scenes:
                convs = extract_conversations_from_scene(
                    scene,
                    lang,
                    use_speaker_prefix=use_prefix,
                    filter_keigo=filter_keigo,
                )
                by_lang[lang].extend(convs)
                added += len(convs)
            stats[lang][source_type] = stats[lang].get(source_type, 0) + added

        by_lang[lang] = dedupe_examples(by_lang[lang])
        rng.shuffle(by_lang[lang])

    print("--- Story stats before balancing ---")
    for lang in ("en", "jp"):
        detail = ", ".join(f"{k}={v}" for k, v in stats[lang].items())
        print(f"  {lang.upper()}: {len(by_lang[lang])} examples (deduped) | sources: {detail}")

    if args.no_balance:
        en_story = by_lang["en"][: args.max_per_lang]
        jp_story = by_lang["jp"][: args.max_per_lang]
    else:
        target = min(len(by_lang["en"]), len(by_lang["jp"]), args.max_per_lang)
        en_story = by_lang["en"][:target]
        jp_story = by_lang["jp"][:target]

    en_lore, jp_lore = load_jsonl_by_lang(args.lore)
    en_casual, jp_casual = load_jsonl_by_lang(args.casual)

    # Upsample direct unprefixed Q&A x2 slightly so the model stays sharp on normal 1-on-1 user chats
    en_direct = (en_lore + en_casual) * 2
    jp_direct = (jp_lore + jp_casual) * 2

    combined = en_story + jp_story + en_direct + jp_direct
    rng.shuffle(combined)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for item in combined:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    multi_count = sum(1 for ex in combined if len(ex["messages"]) > 3)
    print("\n--- Final dataset summary ---")
    print(f"  Speaker prefix on story turns: {use_prefix}")
    print(f"  JP keigo filter enabled: {filter_keigo}")
    print(f"  EN: {len(en_story)} story + {len(en_direct)} direct Q&A = {len(en_story) + len(en_direct)}")
    print(f"  JP: {len(jp_story)} story + {len(jp_direct)} direct Q&A = {len(jp_story) + len(jp_direct)}")
    print(f"  Total: {len(combined)} examples ({multi_count} multi-turn 2-4 turns)")
    print(f"  Saved to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
