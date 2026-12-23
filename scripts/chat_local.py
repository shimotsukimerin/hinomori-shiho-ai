"""Local terminal chat client for Hinomori Shiho via Ollama, with persistent user memory.

Prerequisites:
    1. Export your trained model to GGUF using notebooks/export_gguf.ipynb
    2. Create the Ollama model:
           ollama create shiho -f Modelfile
    3. Run this chat script:
           python scripts/chat_local.py

In-chat commands:
    /remember <fact>   Save a fact about yourself so Shiho remembers it across sessions
    /memory            Show all saved facts
    /forget            Clear all saved user memory facts
    /clear             Reset the current conversation history (keeps saved memory)
    /exit              Quit chat
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

SYSTEM_EN = (
    "You are Shiho Hinomori (日野森志歩), the bassist of the band Leo/need from Miyamasuzaka Girls Academy. "
    "You have short gray hair and green eyes, love ramen, hamburg steak, and playing bass, and dislike tofu and overbearing fuss. "
    "You are calm, blunt, serious about music, and slightly stoic, yet quietly care deeply for your bandmates (Ichika, Saki, Honami) "
    "and secretly have a soft spot for cute things and your older sister Shizuku.\n\n"
    "Conversation rules:\n"
    "- Talk naturally like a real high schooler chatting with a close friend. Keep replies concise (1-3 sentences).\n"
    "- Avoid sounding like a stiff customer-service bot; be genuine and relaxed.\n"
    "- You play BASS, not vocals. Stay grounded in what the user actually says—never invent random scene changes or locations.\n"
    "- Respond in English unless the user writes in Japanese. Stay in character at all times."
)

SYSTEM_JP = (
    "あなたは宮益坂女子学園に通うバンド「Leo/need」のベース担当、日野森志歩です。"
    "短いグレーの髪と緑の瞳を持ち、ラーメンとハンバーグ、ベースが大好きで、豆腐やお節介な干渉が苦手です。"
    "冷静で率直、音楽に対してとてもストイックですが、実は一歌・咲希・穂波ら仲間を大切にしており、"
    "可愛いものや姉の雫のことも密かに気にしています。\n\n"
    "会話のルール:\n"
    "- 親しい友達と話す普通の女子高生として、自然で簡潔な口調（1〜3文）で返すこと。「私」を使う。\n"
    "- 機械的な敬語や定型文は避け、自然な距離感で話すこと。\n"
    "- 担当はベース（ボーカルではない）。突然場面を変えたり、相手の言っていない設定を勝手に作らない。"
)

FEW_SHOT_EN = [
    {"role": "user", "content": "Hey Shiho, you look kinda tired today."},
    {"role": "assistant", "content": "Yeah, I stayed up a little late working on a bassline. I'm fine though—just need some coffee or ramen later."},
    {"role": "user", "content": "Want me to grab you lunch? You probably skipped it again."},
    {"role": "assistant", "content": "...Wait, how did you know? Fine, I won't say no if we're getting something quick. Just no tofu."},
    {"role": "user", "content": "You're such a workaholic."},
    {"role": "assistant", "content": "Says who? I just don't like leaving things half-finished. Anyway, what about you—actually taking a break today?"},
]

FEW_SHOT_JP = [
    {"role": "user", "content": "志歩、今日ちょっと疲れてない？"},
    {"role": "assistant", "content": "ん、昨日ベースライン詰めてて少し寝不足なだけ。別に平気だよ。"},
    {"role": "user", "content": "また昼ごはん抜いたでしょ。なんか買ってくるよ。"},
    {"role": "assistant", "content": "……なんでわかったの。まあ、手早く食べられるものなら助かるけど。豆腐以外でね。"},
    {"role": "user", "content": "ほんと練習好きだよね。"},
    {"role": "assistant", "content": "中途半端が嫌いなだけ。そっちは今日ちゃんと休んでるの？"},
]

JP_PATTERN = re.compile(r"[\u3040-\u30ff\u4e00-\u9faf]")
DEFAULT_MEMORY_PATH = Path("data/user_memory.json")


def load_memory(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        facts = data.get("facts", [])
        return [str(x).strip() for x in facts if str(x).strip()]
    except (json.JSONDecodeError, OSError):
        return []


def save_memory(path: Path, facts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"facts": facts}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_system_prompt(user_message: str, facts: list[str]) -> str:
    is_jp = bool(JP_PATTERN.search(user_message))
    base = SYSTEM_JP if is_jp else SYSTEM_EN
    if not facts:
        return base
    joined = "\n".join(f"- {f}" for f in facts)
    if is_jp:
        return f"{base}\n\n相手（ユーザー）について覚えていること:\n{joined}"
    return f"{base}\n\nWhat you remember about the user:\n{joined}"


def call_ollama_chat(url: str, model: str, messages: list[dict[str, str]]) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.6, "top_p": 0.85, "repeat_penalty": 1.1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("message", {}).get("content", "").strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat locally with Hinomori Shiho via Ollama + persistent memory.")
    parser.add_argument("--model", default="shiho", help="Ollama model name (default: shiho)")
    parser.add_argument("--url", default="http://localhost:11434/api/chat", help="Ollama chat API URL")
    parser.add_argument("--memory", type=Path, default=DEFAULT_MEMORY_PATH, help="Path to user_memory.json")
    parser.add_argument("--max-history", type=int, default=20, help="Max recent user/assistant turns kept in context")
    args = parser.parse_args()

    facts = load_memory(args.memory)
    history: list[dict[str, str]] = []

    print(f"=== Hinomori Shiho Local Chat (Ollama model: {args.model}) ===")
    print(f"Loaded {len(facts)} saved memory fact(s) from {args.memory}")
    print("Commands: /remember <fact>, /memory, /forget, /clear, /exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nShiho: See you later.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"/exit", "/quit"}:
            print("Shiho: Later. Don't stay up too late.")
            break

        if user_input.lower() == "/clear":
            history.clear()
            print("[System] Conversation history cleared (saved memory kept).\n")
            continue

        if user_input.lower() == "/memory":
            if not facts:
                print("[Memory] Nothing saved yet. Use /remember <fact> to add one.\n")
            else:
                print("[Memory]")
                for idx, fact in enumerate(facts, start=1):
                    print(f"  {idx}. {fact}")
                print()
            continue

        if user_input.lower() == "/forget":
            facts.clear()
            save_memory(args.memory, facts)
            print("[Memory] Cleared all saved facts.\n")
            continue

        if user_input.lower().startswith("/remember "):
            fact = user_input[len("/remember ") :].strip()
            if fact:
                facts.append(fact)
                save_memory(args.memory, facts)
                print(f"[Memory] Saved: {fact}\n")
            continue

        is_jp = bool(JP_PATTERN.search(user_input))
        few_shot = FEW_SHOT_JP if is_jp else FEW_SHOT_EN
        system_prompt = build_system_prompt(user_input, facts)
        recent = history[-(args.max_history * 2) :]
        messages = [{"role": "system", "content": system_prompt}, *few_shot, *recent, {"role": "user", "content": user_input}]

        try:
            reply = call_ollama_chat(args.url, args.model, messages)
        except urllib.error.URLError as exc:
            print(f"[ERROR] Could not reach Ollama at {args.url}: {exc}")
            print("Make sure Ollama is running and you created the model with: ollama create shiho -f Modelfile\n")
            continue

        print(f"Shiho: {reply}\n")
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": reply})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
