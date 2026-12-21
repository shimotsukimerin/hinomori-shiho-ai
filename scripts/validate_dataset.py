"""Validate JSONL dataset formatting before uploading to Google Colab for training."""

import json
import sys
from pathlib import Path

VALID_ROLES = {"system", "user", "assistant"}


def validate_jsonl(path: Path) -> int:
    if not path.exists():
        print(f"[ERROR] File not found: {path}")
        return 1

    total = 0
    errors = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            total += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[Line {line_no}] Invalid JSON: {exc}")
                errors += 1
                continue

            messages = obj.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                print(f"[Line {line_no}] 'messages' must be a list with at least 2 items.")
                errors += 1
                continue

            roles = []
            line_ok = True
            for idx, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    print(f"[Line {line_no}, msg {idx}] Must be a JSON object.")
                    line_ok = False
                    break
                role = msg.get("role")
                content = msg.get("content")
                if role not in VALID_ROLES:
                    print(f"[Line {line_no}, msg {idx}] Invalid role: {role!r}")
                    line_ok = False
                if not isinstance(content, str) or not content.strip():
                    print(f"[Line {line_no}, msg {idx}] 'content' is empty or not a string.")
                    line_ok = False
                roles.append(role)

            if line_ok and "assistant" not in roles:
                print(f"[Line {line_no}] Missing 'assistant' reply.")
                line_ok = False

            if not line_ok:
                errors += 1

    print(f"Checked {total} lines in {path}.")
    if errors:
        print(f"Found {errors} invalid line(s). Please fix them before training!")
        return 1

    print("Valid! Dataset is ready to upload to Google Colab.")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/shiho_dataset_train.jsonl")
    raise SystemExit(validate_jsonl(target))
