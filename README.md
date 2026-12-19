# RecallRx — Final Frontend + Abdul's Backend (merged)

**Backend by Abdul Qadoos** (`modules/backend.py`, from
`abdulqadoos-cloud/Robbins-pathology-rag`): FAISS + Sentence
Transformers (`all-MiniLM-L6-v2`) retrieval over Robbins Pathology
with PDF page citations, Groq `openai/gpt-oss-120b` (via the OpenAI
client) MCQ generation + cited book chat, CSV/JSON quiz export.
**Frontend by Sana Asif** (`app.py`): the design below. Generated
MCQs play through the same confidence + zones UI as the demo case;
book chat is in **Ask your book** with a retrieved-excerpts expander.

> 🚨 **URGENT — exposed API key:** Abdul's public repo has a real
> `GROQ_API_KEY` hardcoded in `app.py`. It was **not** copied into
> this package (Secrets/env only, empty fallback). Abdul must
> **rotate/revoke that key now**, remove it from the code, and purge
> it from git history — anyone can see and abuse it.

Sana's frontend for the HEC Pak Angels GenAI mid-term hackathon
(submission Sunday 20 Dec 2026), built as a drop-in `app.py` for
Abdul Qadoos's backend repo `abdulqadoos-cloud/Robbins-pathology-rag`
(Streamlit + FAISS + Sentence Transformers + Groq `openai/gpt-oss-120b`,
Robbins Pathology chat with page citations, MCQ generation, export).

**Design:** deep teal-green night-ward theme, interactive medical
background (monitor dots + crosses repel from the mouse, ECG line,
background turns deep red on Danger), one clean screen at a time,
English MCQs (Case → Q → A/B/C/D), Sure / Not sure / Guess confidence,
four zones (Danger / Gap / Lucky / Solid), calibration Mirror,
4-step first-visit tour, streak badge, live vitals with red-flag
flashing, nurse voice (browser speech), shift-handover summary.

## Run (2 minutes)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then: **Load demo case** → answer → choose **Sure** → deliberately pick
a wrong answer → red Danger takeover. Then open **🪞 Mirror**.

The demo case is built into the code AND in `data/golden_case.json`, so
the app never crashes or opens empty — even with no book index, no API
key, and no data files. Demo content is labelled and shows **no fake
page citation**.

## Secrets (Groq only)

Streamlit Cloud → Settings → Secrets, or local `.streamlit/secrets.toml`
(copy `.streamlit/secrets.toml.example`):

```toml
GROQ_API_KEY = "your-key-here"
```

Never hardcode the key, never commit `secrets.toml`.

## Book index files (private — not in this package)

`book.index` and `chunks.pkl` are **not included** here:
`chunks.pkl` contains copyrighted Robbins textbook text. Copy both
files from Abdul's repo into this folder locally (repo root, next to
`app.py`) and keep them private — `.gitignore` already covers them,
plus `.streamlit/secrets.toml`. Never commit or publish them.
Without them the app still runs on the golden demo case; **New case
from my book** and **Ask your book** need the index + Groq key.

⚠️ **Repo privacy:** Abdul's repo is currently public with
`chunks.pkl` (Robbins text) and the hardcoded key in it. Make it
private, or remove both, before judges look.

## Files

- `app.py` — Sana's frontend (design, zones UI, Mirror, tour)
- `modules/backend.py` — Abdul's backend: `load_assets`,
  `retrieve_chunks`, `call_groq`, `generate_mcqs`, `ask_book`,
  `mcqs_to_csv` (key from Secrets/env only)
- `modules/logic.py` — zones, calibration, red-flag vitals, handover
  (pure Python, unit-tested)
- `.gitignore` — keeps `book.index`, `chunks.pkl`, secrets out of git
- `data/golden_case.json` — DKA demo case, 3 steps, English
- `data/rotations.json` — rotations and topics
- `tests/test_logic.py` + `tests/test_backend.py` — run both with
  `python3 tests/test_logic.py && python3 tests/test_backend.py`
  (backend tests need no faiss/model download)
- `.streamlit/config.toml` — dark teal theme
- `requirements.txt` — Abdul's exact five: streamlit, openai,
  faiss-cpu, numpy, sentence-transformers

## 30-second demo beat

1. Tour (skip if rehearsed) → **Load demo case**. Nurse voice speaks
   the call; glucose card flashes 🚩 RED FLAG.
2. Pick a wrong answer, choose **Sure**, **Check answer** — background
   and phone flash red: "You were sure, but you were wrong."
3. Show compare view (your answer vs correct) + explanation.
4. Open **Mirror**: one big overconfidence gap number, Danger tile
   throbbing, shift-handover summary at the bottom.

Record a backup screen video of this exact flow before submission.

## Known limits (honest)

- Streamlit was not installed in the build environment, so the app was
  syntax-checked and logic-tested but **not run end-to-end**. First
  real run test is still needed (steps above).
- Nurse voice uses browser `speechSynthesis`; some browsers block
  autoplay until a click — the **Replay nurse call** button covers it.
- Interactive background injects a fixed canvas into the parent page;
  if a browser blocks that, the CSS teal gradient remains (no crash).
- Pure-Streamlit option buttons mean option text is in the page; the
  correct-answer key is revealed only after Check. For strict answer
  privacy, move options into a `declare_component` that never receives
  `correct_answer`.
- Tour is a tip card with dots + Skip (session-state flag), not a
  DOM spotlight over Streamlit widgets.
- Red-flag vitals are a teaching display on fictional cases only —
  RecallRx is a revision tool, not a clinical decision tool.
