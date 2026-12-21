# Hinomori Shiho AI Model (Text Chat — EN / JP)

A beginner's attempt (Istg one day this shit will be better than c.ai 🐧) to fine tune **Google Gemma 4 E4B** (`google/gemma-4-E4B-it`) into a text-chat persona of my waifu aka **Hinomori Shiho (日野森 志歩)** from *Project SEKAI: Colorful Stage! feat. Hatsune Miku*, export it to **GGUF**, and run it locally.

---

## Too Long Dont Read

Here's the .gguf file:
[`shimotsukimerin/hinomori-shiho-ai`](https://huggingface.co/shimotsukimerin/hinomori-shiho-ai)

---

## Notes
- **Base Model:** [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (Apache 2.0, ~4.5B effective parameters, 128K context window, veri gud EN/JP support).
- **Adaptive Colab Training:** Automatically uses **Full `bf16` LoRA** on **L4 (24GB) / A100** GPUs and falls back to **4-bit QLoRA** on **T4 (15GB)** GPUs or `google/gemma-4-12B-it`.
- **Clean (I guess so) Bilingual Dataset Pipeline:** Extracts and balances **EN / JP** dialogues from [`ci-ke/ProjectSekai-story`](https://github.com/ci-ke/ProjectSekai-story), merges consecutive lines, filters inner thoughts / flashbacks / April Fools / overly formal Japanese keigo, preserves multi-turn exchanges (2–4 turns), prefixes story speakers to avoid misaddressing the user, and mixes in direct lore & casual 1-on-1 Q&A.
- **Local Offline Chat + Memory:** Ready-to-use Ollama `Modelfile` and terminal chat client (`scripts/chat_local.py`) with multi-turn history and persistent `data/user_memory.json`.

---

## Project Structure

```text
hinomori-shiho-ai/
├── README.md                            # Project documentation
├── Modelfile                            # Ollama model definition
├── prompts/
│   ├── system_prompt.md                 # EN / JP system prompts (training & inference)
│   └── character.md                     # Character profile & backstory
├── data/
│   ├── shiho_lore_qa.jsonl              # Lore Q&A examples (20 EN + 20 JP)
│   ├── shiho_casual_qa.jsonl            # 1-on-1 chat examples (14 EN + 14 JP)
│   ├── shiho_dataset_train.jsonl        # Generated full training dataset (git-ignored)
│   └── user_memory.json                 # Local persistent user memory (git-ignored)
├── scripts/
│   ├── build_dataset_from_repo.py       # Build dataset from ProjectSekai-story
│   ├── parse_transcript_to_jsonl.py     # Convert plain 'Speaker: Dialogue' text into JSONL
│   ├── validate_dataset.py              # Validate JSONL format before training
│   └── chat_local.py                    # Local Ollama chat client
└── notebooks/
    ├── train.ipynb                      # Fine-tune Gemma 4 E4B on Google Colab
    └── export_gguf.ipynb                # Merge LoRA adapter & export to GGUF (Q8_0 / Q4_K_M)
```

*(Note: `data/shiho_dataset_train.jsonl`, `data/user_memory.json`, and exported `.gguf` weights are git-ignored so you can generate and keep them locally.)*

---

## Quick Start

### 1. Build the Training Dataset
Clone [`ci-ke/ProjectSekai-story`](https://github.com/ci-ke/ProjectSekai-story) alongside this repository, then run the dataset builder and validator:

```bash
git clone https://github.com/ci-ke/ProjectSekai-story.git ../ProjectSekai-story
python scripts/build_dataset_from_repo.py --repo ../ProjectSekai-story
python scripts/validate_dataset.py data/shiho_dataset_train.jsonl
```

By default, this generates **`data/shiho_dataset_train.jsonl`** (**1,888 balanced examples**: 944 EN + 944 JP, combining Shiho's `card` side stories, `area` talks, Leo/need `main` story, and direct lore/casual Q&A).
To include event chapters where Shiho appears frequently (`>= 15` lines):

```bash
python scripts/build_dataset_from_repo.py --repo ../ProjectSekai-story --include-events --max-per-lang 1500
```

### 2. Request Hugging Face Access (One-Time)
1. Log in to [Hugging Face](https://huggingface.co/) and accept the license on [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it).
2. Create a **Read** Access Token under **Settings → Access Tokens**.

### 3. Fine-Tune on Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/train.ipynb`.
2. Go to **Runtime → Change runtime type** and select **L4 GPU** (recommended) or **T4 GPU** (or **A100 GPU** if you feel like wasting the world's computing power lol)
3. Add your token as `HF_TOKEN` in Colab **Secrets** (key icon on the left sidebar) and enable *Notebook access*.
4. Upload `data/shiho_dataset_train.jsonl` to the Colab **Files** sidebar.
5. Run the notebook and download `shiho-gemma4-e4b-adapter.zip`.

### 4. Export to GGUF (for Ollama / LM Studio)
1. Open a fresh Colab runtime (**L4 GPU** recommended but again you may fuck your wallet by using higher end GPU) and upload `notebooks/export_gguf.ipynb`.
2. Upload `shiho-gemma4-e4b-adapter.zip` and wait until the upload completes 100%.
3. Run the notebook to merge the LoRA weights and export `shiho-gemma4-e4b-Q8_0.gguf` (or change `QUANT_TYPE = "Q4_K_M"` for a smaller ~3.5–4.5 GB file).

### 5. Run Offline Locally with Ollama
Place the exported `.gguf` file next to `Modelfile`, install [Ollama](https://ollama.com/), and run:

```bash
ollama create shiho -f Modelfile
python scripts/chat_local.py
```

#### Local Chat Commands (`scripts/chat_local.py`)
- `/remember <fact>` — Save a persistent memory fact about yourself (stored in `data/user_memory.json`)
- `/memory` — List all saved memory facts
- `/forget` — Clear saved memory
- `/clear` — Reset current conversation history (keeps saved memory)
- `/exit` — Quit

You can also load the `.gguf` file directly in **LM Studio** and paste the EN or JP prompt from `prompts/system_prompt.md`.

---

## Disclaimer & Credits
- This is a **non-commercial, fan-made** project for delusional use.
- **Hinomori Shiho** and *Project SEKAI: Colorful Stage! feat. Hatsune Miku* are trademarks/copyrights of **SEGA / Colorful Palette / Crypton Future Media**.
- Story text source: [`ci-ke/ProjectSekai-story`](https://github.com/ci-ke/ProjectSekai-story).
- Base model: [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) by Google (Apache 2.0).
