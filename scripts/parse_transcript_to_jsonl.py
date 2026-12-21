"""Convert raw 'Speaker: Dialogue' transcripts into a QLoRA-ready JSONL dataset.

Usage:
    python scripts/parse_transcript_to_jsonl.py data/raw_shiho.txt data/shiho_dataset.jsonl

Input format (e.g., copied from Sekaipedia):
    Ichika: Shiho, are you staying late to practice again?
    Shiho: Yeah. Just want to tighten up the chorus transition.

    ---   (use a blank line or '---' to separate different scenes)

    咲希: 志歩ちゃん、今日ラーメン食べに行かない？
    志歩: うん、練習が終わったらね。

Automatically detects Shiho by the names 'Shiho', 'Hinomori Shiho', '志歩', '日野森志歩'.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SHIHO_NAMES = {"shiho", "hinomori shiho", "shiho hinomori", "志歩", "日野森志歩", "日野森 志歩"}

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

LINE_PATTERN = re.compile(r"^\s*([^:：]{1,40})\s*[:：]\s*(.+?)\s*$")
JP_CHAR_PATTERN = re.compile(r"[\u3040-\u30ff\u4e00-\u9faf]")


def is_shiho(speaker: str) -> bool:
    return speaker.strip().lower() in SHIHO_NAMES


def is_japanese(text: str) -> bool:
    return bool(JP_CHAR_PATTERN.search(text))


def split_scenes(raw_text: str) -> list[list[tuple[str, str]]]:
    scenes: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("---") or stripped.startswith("==="):
            if current:
                scenes.append(current)
                current = []
            continue

        match = LINE_PATTERN.match(stripped)
        if not match:
            continue

        speaker, content = match.group(1).strip(), match.group(2).strip()
        if content:
            current.append((speaker, content))

    if current:
        scenes.append(current)
    return scenes


def build_examples(scenes: list[list[tuple[str, str]]], include_speaker_prefix: bool = False) -> list[dict]:
    examples: list[dict] = []

    for scene in scenes:
        for i in range(1, len(scene)):
            prev_speaker, prev_text = scene[i - 1]
            curr_speaker, curr_text = scene[i]

            if not is_shiho(curr_speaker) or is_shiho(prev_speaker):
                continue

            user_content = f"{prev_speaker}: {prev_text}" if include_speaker_prefix else prev_text
            system_prompt = SYSTEM_JP if is_japanese(curr_text) else SYSTEM_EN

            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": curr_text},
                    ]
                }
            )

    return examples


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: python scripts/parse_transcript_to_jsonl.py <input.txt> <output.jsonl>")
        return 1

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    if not input_path.exists():
        print(f"[ERROR] File not found: {input_path}")
        return 1

    raw_text = input_path.read_text(encoding="utf-8")
    scenes = split_scenes(raw_text)
    examples = build_examples(scenes, include_speaker_prefix=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    jp_count = sum(1 for ex in examples if is_japanese(ex["messages"][-1]["content"]))
    en_count = len(examples) - jp_count
    print(f"Processed {len(scenes)} scenes -> generated {len(examples)} dialogue pairs (EN: {en_count}, JP: {jp_count}).")
    print(f"Saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
