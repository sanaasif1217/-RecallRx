# RecallRx — Catching Confident Mistakes Before They Reach Patients

**HEC Pak Angels Generative AI Cohort · Mid-Term Hackathon**

**Project repository:** https://github.com/sanaasif1217/-RecallRx

![Streamlit](https://img.shields.io/badge/Streamlit-Python-FF4B4B)
![RAG](https://img.shields.io/badge/RAG-FAISS%20%2B%20Sentence%20Transformers-0D9488)
![LLM](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-F59E0B)
![Status](https://img.shields.io/badge/status-hackathon%20project-555555)

Other revision apps tell a house officer whether an answer was right or
wrong. **RecallRx also asks how sure they were** — because the most
dangerous mistake on a ward is not the one you know you don't know.
It is the one you were *sure* about, and wrong.

RecallRx turns a house officer's own textbook into short "3 AM Call"
cases. For every question the learner picks an answer **and** states
their confidence — Sure, Not sure, or Guess — before the answer is
checked. A confident wrong answer triggers the red **Danger Zone**;
the calibration **Mirror** then shows the gap between how sure they
felt and how right they actually were, so revision starts where the
risk is, not where the comfort is.

> 🚨 **Security action required (backend source repo):** the original
> backend repository (`abdulqadoos-cloud/Robbins-pathology-rag`)
> currently contains a real `GROQ_API_KEY` hardcoded in its `app.py`,
> and a `chunks.pkl` file holding copyrighted Robbins textbook text.
> That key was **not** copied into this project — RecallRx reads the
> key from Streamlit Secrets / environment only. The exposed key must
> be **rotated/revoked immediately**, removed from the code and git
> history, and that repository made private (or the key and
> `chunks.pkl` removed) before it is shared further.

## Contents

- [The problem](#the-problem)
- [What RecallRx does](#what-recallrx-does)
- [The four zones](#the-four-zones)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [The 30-second demo](#the-30-second-demo)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Safety and honesty](#safety-and-honesty)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Team](#team)
- [License](#license)

## The problem

MBBS is years of theory. During the house job, that theory fades —
while the responsibility does not. A house officer on night duty is
called to a bedside and must act on what they remember, under time
pressure, often alone.

Existing question banks measure correctness only. They cannot tell
the difference between:

- *"I knew that"* — reliable knowledge,
- *"I got lucky"* — correct today, gone tomorrow, and
- *"I was sure"* — and wrong, which is the answer most likely to
  reach a patient.

RecallRx is built around that third case.

## What RecallRx does

| Feature | What it does |
| --- | --- |
| 📞 **3 AM Call cases** | Short fictional ward cases in exam-style English: read the case, answer A–D, state your confidence, then check |
| 🔴 **Danger Zone takeover** | Sure + wrong turns the phone and the whole background red: *"You were sure, but you were wrong. Fix this first."* |
| 🪞 **Calibration Mirror** | One big number — your overconfidence gap — with "You thought vs Reality" bars and per-concept tiles (Danger throbs red) |
| 📖 **Grounded in your own book** | MCQs and explanations are generated only from retrieved textbook excerpts, with PDF page citations taken from retrieval metadata — never invented |
| 🔊 **Nurse voice** | The nurse call is spoken aloud (browser speech, replay button, mute toggle) |
| 🚩 **Red-flag vitals** | Dangerous case vitals (e.g. glucose ≥ 400, SpO₂ < 90) flash with a RED FLAG badge, from a simple rule layer |
| 📋 **Shift handover summary** | End-of-case summary built only from your session: cases done, Danger hits, gaps, and what to revise tomorrow first |
| 🎓 **First-visit tour** | A 4-step guided tour (case → answer → confidence → Danger Zone), skippable |
| ⬇ **Export** | Attempts CSV, Danger/Gap concepts for Anki, generated MCQs as CSV/JSON |
| ▶ **Demo case built in** | A labelled fictional DKA case ships with the app, so it runs and demos even with no book index and no API key |

The interface is a deep teal-green "night ward" design: an interactive
medical background (monitor dots and crosses that move away from the
cursor, a faint ECG line), one clean screen at a time, live vitals
cards, and a progress bar — built to be understood in seconds and
remembered after a 3-minute demo.

## The four zones

Every answer is graded on correctness **and** confidence:

|  | Correct | Wrong |
| --- | --- | --- |
| **Sure** | 🟢 **Solid** — reliable knowledge | 🔴 **Danger** — fix this first |
| **Not sure / Guess** | 🟡 **Lucky** — shaky, will return | 🔵 **Gap** — now you know what to revise |

"Not sure" and "Guess" stay distinct in the stored data even where
they share a zone, because the Mirror's calibration math uses the
stated confidence level (Sure ≈ 90%, Not sure ≈ 55%, Guess ≈ 25%).

## How it works

```text
House officer picks rotation + topic
        │
        ▼
Retrieval (backend, by Abdul Qadoos)
  FAISS index over Robbins Pathology chunks
  Sentence Transformers (all-MiniLM-L6-v2), normalized search,
  score filter + table-of-contents noise skipped
        │
        ▼
Generation (Groq, openai/gpt-oss-120b)
  MCQs written strictly from the retrieved excerpts;
  page references restricted to pages actually retrieved
        │
        ▼
3 AM Call (frontend, by Sana Asif)
  Case → answer A–D → confidence (Sure / Not sure / Guess)
  → zone → explanation with verified page citation
        │
        ▼
Mirror + handover
  Calibration gap, concept tiles, revision priorities, export
```

Two honesty rules are enforced in code, not just in the pitch:

- **Citations are never invented.** Generated page references are
  kept only if they match a page that retrieval actually returned,
  and inline citations in book-chat answers are stripped if their
  page was not retrieved.
- **The demo never fakes a source.** The built-in demo case is
  labelled as a demo and shows no book citation at all.

If the book index or API key is missing, the app does not crash or
open empty — it falls back to the demo case and says so.

## Tech stack

| Layer | Technology |
| --- | --- |
| Frontend / UI | Streamlit + custom HTML/CSS/JS components (interactive background, nurse voice via browser `speechSynthesis`) |
| Retrieval | FAISS + Sentence Transformers (`all-MiniLM-L6-v2`) |
| Generation | Groq `openai/gpt-oss-120b` via the OpenAI client |
| Logic | Pure-Python zones, calibration, red-flag rules, handover (`modules/logic.py`, unit-tested) |
| Data | Local FAISS index + chunk metadata (private, not in this repo — see below) |

## Getting started

```bash
git clone https://github.com/sanaasif1217/-RecallRx.git
cd -- -RecallRx
pip install -r requirements.txt
streamlit run app.py
```

That is enough to run the demo case. For book-generated cases and
book chat you also need:

1. **A Groq API key** in Streamlit Secrets (Streamlit Cloud →
   Settings → Secrets) or a local `.streamlit/secrets.toml`
   (copy `.streamlit/secrets.toml.example`):

   ```toml
   GROQ_API_KEY = "your-key-here"
   ```

   Never hardcode the key and never commit `secrets.toml`.

2. **The book index files** `book.index` and `chunks.pkl`, copied
   locally into the repo root (next to `app.py`) from the backend
   author's machine. They are **not in this repository**:
   `chunks.pkl` contains copyrighted Robbins textbook text, so both
   files stay private. `.gitignore` already excludes them, along with
   `.streamlit/secrets.toml`.

Without either, the app still runs on the built-in demo case;
**New case from my book** and **Ask your book** need the index + key.

## The 30-second demo

1. **Load demo case** — the nurse call is spoken aloud; the glucose
   card flashes 🚩 RED FLAG.
2. Pick a wrong answer, choose **Sure**, press **Check answer** —
   phone and background flash red: *"You were sure, but you were
   wrong."*
3. Show the compare view (your answer vs the correct answer) and the
   explanation.
4. Open the **Mirror** — one big overconfidence gap number, the
   Danger tile throbbing, and the shift-handover summary.

Record a backup screen video of this exact flow before any live demo.

## Project structure

```text
RecallRx/
├── app.py                        # Frontend (Sana Asif): design, zones UI,
│                                 # Mirror, tour, nurse voice, red flags
├── modules/
│   ├── backend.py                # Backend (Abdul Qadoos): FAISS retrieval,
│   │                             # Groq MCQ generation, cited book chat, export
│   └── logic.py                  # Zones, calibration, red-flag rules,
│                                 # handover — pure Python, unit-tested
├── data/
│   ├── golden_case.json          # Labelled fictional DKA demo case (3 steps)
│   └── rotations.json            # Rotations and topics
├── tests/
│   ├── test_logic.py             # Zones / calibration / red flags / handover
│   └── test_backend.py           # Parsing, citations, CSV, no-key fallback
├── .streamlit/
│   ├── config.toml               # Deep teal-green theme
│   └── secrets.toml.example      # Copy to secrets.toml (never commit the real one)
├── requirements.txt
└── .gitignore                    # Keeps book data + secrets out of git
```

## Testing

```bash
python3 tests/test_logic.py
python3 tests/test_backend.py
```

Both suites are standard-library only — no FAISS, model download, or
network needed. They cover the four zones (with Not sure / Guess kept
distinct), calibration math, red-flag thresholds, handover content,
JSON parsing, page-reference normalization, citation sanitizing, CSV
export columns, MCQ-to-case conversion, and the no-hardcoded-key
fallback. All Python files are also syntax-checked with `py_compile`.

Honest status: the app was built and logic-tested in an environment
without Streamlit installed, so a full end-to-end run test
(install → run → demo case → Danger → Mirror → book case) is the
first thing to do on a real machine before submission.

## Safety and honesty

- RecallRx is a **revision tool**. All cases are fictional. It is
  **not a clinical decision tool** and must not be used for
  real-patient decisions.
- **RAG is retrieval, not training.** The model is not trained on the
  textbook; relevant excerpts are retrieved and the questions are
  written from those excerpts, with page citations.
- Users revise from **their own book**; copyrighted textbook data is
  kept private and is not published in this repository.
- No "world's first" claims. RAG question generation is common; the
  differentiator here is **confidence calibration** — grading how
  sure you were, not only whether you were right.
- Numbers shown in the Mirror come only from the learner's own
  answers in the session. Nothing is pre-filled or invented — the
  streak/case counter starts at zero.
- Red-flag vitals are a teaching display on fictional cases, from a
  simple threshold rule layer. They never assess a real patient.

## Limitations

- Book-generated cases need the private index files and a Groq key;
  without them only the demo case runs.
- Nurse voice uses the browser's `speechSynthesis`; some browsers
  block autoplay until a click — the **Replay nurse call** button
  covers that.
- The interactive background injects a fixed canvas into the page;
  if a browser blocks that, the teal gradient theme remains.
- Option buttons are native Streamlit widgets, so option text is in
  the page; the correct-answer key is revealed only after checking.
  Strict answer privacy would move options into a custom component
  that never receives the answer key.
- Calibration uses three confidence levels mapped to fixed scores
  (90 / 55 / 25) — simple and explainable, not a fitted model.
- Spaced repetition is currently a revision-priority list
  (Danger first, then Gap), not a full scheduling algorithm.

## Roadmap

- Spaced repetition scheduling (1 / 3 / 7 days) per concept
- Rotation mode with ward-specific topic sets (Medicine, Surgery,
  Gynae, Paediatrics, Emergency)
- "3 AM Call" branching scenarios with follow-up decisions
- Calibration history over time, per rotation
- Optional Roman Urdu explanations alongside English questions
- Strict answer privacy via a custom phone component
- Pilot with real house officers and measure calibration change

## Team

| Member | Role |
| --- | --- |
| **Sana Asif** | Frontend / UI — product design, confidence + zones experience, Mirror, tour, demo |
| **Abdul Qadoos** | Backend / RAG — Robbins retrieval, MCQ generation, cited book chat, export |

Built for the HEC Pak Angels Generative AI cohort mid-term hackathon
(submission Sunday 20 December 2026).

**AI assistance:** parts of this project's code and documentation were
developed with AI assistance and were reviewed, tested and directed
by the team.

## License

Hackathon project — no license granted yet. Textbook content belongs
to its publisher and is not included in this repository.
