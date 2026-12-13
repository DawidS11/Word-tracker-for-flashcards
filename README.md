# Word-tracker-for-flashcards

A macOS command-line tool that transcribes everything your Mac plays (system audio output) and tracks which words you hear within a target frequency range, together with the context they appear in. A second script turns a session into Anki flashcards.

## The problem

Learning new vocabulary gets tricky once you reach a high level in a foreign language. You may understand a word from context in the moment but never actually remember it. The tracker runs in the background while you learn passively, for example while watching a movie. It saves words that may be of interest, so you can add them to your flashcard decks later instead of pausing the movie to write them down. It also saves the latest context of each word, so you can see exactly how it was used.

## Example card

| Front | Back |
|---|---|
| lleva un vestido de seda XXX1 | morado (XXX1=morada) |

## Overview

Transcription runs locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Audio is captured with [catap](https://pypi.org/project/catap/), which uses Apple's Core Audio taps, so no virtual audio driver is needed and your volume keys keep working.

The workflow has two steps:

1. `tracker.py` listens and writes a session file (JSON).
2. `export_anki.py` converts that file into an Anki import file.

## How it works

1. `catap` taps the system audio output and streams it to the script as mono float32 audio.
2. Audio is collected in 30-second chunks, silence is skipped, and each chunk is transcribed.
3. [spaCy](https://spacy.io) reads the transcribed text and reduces each word to its base dictionary form (**lemma**) using the surrounding words (e.g., *hablábamos* → *hablar*; *seda morada* → *morado*, but *su última morada* → *morada*).
4. Words are lowercased. A capitalized word that doesn't start a sentence is marked as a proper noun. Each word and its lemma are fed into a sliding window of the last **N** words.
5. Each time the window is full, the lemma in the middle (`window[N // 2]`) is checked and tracked:
   - **Proper nouns** are skipped.
   - **`ignored`**: if the lemma is already in this set, it is skipped immediately.
   - **Zipf frequency check**: if `--zipf-range` is set, the lemma's frequency is checked via [wordfreq](https://github.com/rspeer/wordfreq). Lemmas outside the range are added to `ignored` and skipped.
   - **`counts`**: `lemma -> int`, incremented every time the lemma is the center word.
   - **`contexts`**: `lemma -> {"text": ..., "words": [...]}`, the window text and every form of the lemma that appears in it. By default, it is saved from the first occurrence (or once the count is higher than `--min-occurrences`, if set). Each new occurrence overwrites it, so the latest context is always the one kept.
   - **Optional auto-pruning**: if `--max-occurrences` is set and a lemma's count exceeds it, the lemma is deleted from both `counts` and `contexts` and added to `ignored` so it isn't counted again.

## Requirements

- macOS 14.2 or newer
- Python 3.11 or newer

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install catap faster-whisper numpy scipy spacy wordfreq
python -m spacy download es_core_news_sm
```

The last line installs the Spanish spaCy model. For other languages, see [spaCy models](#spacy-models). The first run also downloads the Whisper model.

## Permissions

The first capture asks for system audio recording permission for your terminal app. If it doesn't, enable it in **System Settings → Privacy & Security → Screen & System Audio Recording**, then fully restart the terminal. Without permission, macOS delivers silence.

## Usage

```bash
python tracker.py
```

Play something with speech. Audio is transcribed about every 30 seconds, and results are written to the session file (the transcript is not printed).

To stop, type **`q`** and press **Enter**, or press **Ctrl-C once**. The script then transcribes the audio collected since the last chunk (if it is at least 1 second long) and saves the session. Press Ctrl-C a second time to quit immediately, without transcribing the remaining audio.

```bash
python tracker.py --language es --zipf-range 1.0 3.6       # Spanish C1+ vocabulary only
python tracker.py --language es --zipf-range 3.6 4.4       # Spanish B2 vocabulary only
python tracker.py --context-words 9 --min-occurrences 2    # 9-word context, save from 3rd occurrence
python tracker.py --max-occurrences 10                     # ignore words once seen more than 10 times
python tracker.py --model base                             # smaller, faster Whisper model
python tracker.py --language en --model small.en           # English audio
python tracker.py --spacy-model es_core_news_md            # larger lemmatization model
python tracker.py --language auto                          # detect language per chunk (no lemmatization)
python tracker.py --resume sessions/<file>.json            # continue from an earlier session
```

## spaCy models

Each language needs its own model, downloaded once with `python -m spacy download <name>`.

| `--language` | Default model |
|---|---|
| `es` | `es_core_news_sm` |
| `en` | `en_core_web_sm` |
| `de` | `de_core_news_sm` |
| `fr` | `fr_core_news_sm` |
| `it` | `it_core_news_sm` |
| `pt` | `pt_core_news_sm` |

For any other language, pass a model with `--spacy-model`. If the small model lemmatizes poorly, try the medium one (for example `es_core_news_md`).

## Understanding Zipf Frequency (`--zipf-range`)

`wordfreq` measures how common a word is using the **Zipf scale**—a base-10 logarithmic scale ranging roughly from **0** (never seen) to **8** (the most frequent function words like *de*, *la*, *que*).

Specifically, a word's Zipf value equals $\log_{10}(\text{occurrences per billion words})$:
* **Zipf 7.0** = 10,000,000 times per billion words (1 in every 100 words)
* **Zipf 5.0** = 100,000 times per billion words (1 in every 10,000 words)
* **Zipf 3.0** = 1,000 times per billion words (1 in every 1,000,000 words)
* **Zipf 1.0** = 10 times per billion words (1 in every 100,000,000 words)

Because this script lemmatizes words *before* checking their Zipf score, rare conjugations of basic verbs (like *hablásemos*) are evaluated using their root infinitive (*hablar*) and filtered out as beginner vocabulary.

### Estimated Zipf Values by CEFR Level (Spanish)

Because CEFR levels are defined by communicative ability rather than strict frequency cutoffs, Zipf bands are approximations—for example, topic-specific words (like *aduana* or *embarque*) may have lower corpus frequencies than abstract B2/C1 verbs. However, the bands below serve as reliable targets for filtering:

| CEFR Level | Est. Vocabulary Rank (Lemmas) | Approx. Zipf Band | Examples (Lemmas) | `--zipf-range` (This Level Only) | `--zipf-range` (This Level & Above) |
|---|---|---|---|---|---|
| **A1** (Beginner) | Top ~500 | **5.5 – 7.8** | *ser, tener, casa, día, querer, bueno* | `5.5 7.8` | `1.0 7.8` (all words) |
| **A2** (Elementary) | ~500 – 1,500 | **4.9 – 5.5** | *empezar, viaje, barrio, recordar, barato* | `4.9 5.5` | `1.0 5.5` (filters out A1) |
| **B1** (Intermediate) | ~1,500 – 3,000 | **4.4 – 4.9** | *averiguar, entorno, orgullo, lograr, ventaja* | `4.4 4.9` | `1.0 4.9` (filters out A1–A2) |
| **B2** (Upper Intermediate) | ~3,000 – 5,500 | **3.6 – 4.4** | *imprescindible, desempeñar, matiz, abordar* | `3.6 4.4` | `1.0 4.4` (filters out A1–B1) |
| **C1** (Advanced) | ~5,500 – 9,000 | **3.0 – 3.6** | *eludir, menoscabar, idóneo, socavar, auge* | `3.0 3.6` | `1.0 3.6` (filters out A1–B2) |
| **C2** (Mastery & Niche) | ~9,000+ | **1.0 – 3.0** | *acervo, soslayar, ignoto, denostar, baladí* | `1.0 3.0` | `1.0 3.0` (filters out A1–C1) |

* **How `MIN` and `MAX` work together:** `MAX` filters out words that are *too easy* (more common than your target level), while `MIN` filters out words that are *too rare* (above your target level, hyper-niche jargon, or Whisper transcription typos).
* **Choosing `MIN` when targeting "Level & Above":** A `MIN` around **`1.0`** captures deep C2 and specialized terms while still filtering out Whisper phonetic hallucinations and non-words (which typically score `0.0 – 0.8`). If you want even rarer technical/literary terms, lower `MIN` to `0.5` or `0.0`.
* **Tip on tuning:** If `--zipf-range 1.0 3.6` still lets through words you already know well, lower `MAX` to `3.4` or `3.3`.

## Options

| Flag | Default | What it does |
|---|---|---|
| `--context-words N` | `25` | Number of words captured as context, including the center word. An odd number gives a true center with an equal number of words on each side. Larger values give longer contexts. |
| `--min-occurrences N` | none | A lemma's context is stored once its count is **higher** than `N` (e.g., `--min-occurrences 2` saves from the 3rd occurrence), which helps filter out one-off transcription noise. When omitted, contexts are saved from the 1st occurrence. Must be lower than `--max-occurrences` if both are set. |
| `--max-occurrences N` | none | When a lemma's count exceeds `N`, it is deleted from `counts` and `contexts` and added to `ignored`. When omitted, there is no upper limit. |
| `--zipf-range MIN MAX` | none | Keep only lemmas whose Zipf frequency falls within `[MIN, MAX]` on a 0–8 scale. Requires a specific `--language` (cannot be used with `auto`). |
| `--model NAME` | `small` | Whisper model size: `tiny`, `base`, `small`, `medium` (larger models are more accurate but slower). Add `.en` (for example `small.en`) for English-only versions. Each model is downloaded on first use. |
| `--language CODE` | `es` | Language of the audio, as a code (`es`, `en`, `de`, ...). Use `auto` to let Whisper detect the language of each chunk; words are then tracked as spoken, without lemmatization. |
| `--spacy-model NAME` | by language | spaCy model used for lemmatization. Ignored with `--language auto`. |
| `--out-dir DIR` | `sessions` | Folder where session files are written. It is created if it does not exist. |
| `--resume FILE` | none | Start from the `counts`, `contexts`, and `ignored` list of an earlier session file. Saved lemmas are kept as they are. The sliding window itself is not saved, so it starts empty. |

Run `python tracker.py --help` to see the list in the terminal.

## Output

Each run writes one file to `sessions/`, named with its start and end time:

```
sessions/session_2026-12-12_19-30-05_to_2026-12-12_19-52-41.json
```

While running, the file is named `..._running.json` (it appears after the first chunk with speech). It is renamed when the session ends. If the process is killed, the file keeps the `_running` name and its end time stays `null`. Each file contains the session metadata (`start`, `end`, `model`, `language`, `context_words`, `min_occurrences`, `max_occurrences`, `zipf_range`, `resumed_from`), the `counts` map, the `contexts` map, and the `ignored` lemma list.

## Export to Anki

```bash
python export_anki.py sessions/<file>.json
python export_anki.py sessions/<file>.json --deck "Spanish::C1" --tags "podcast c1"
```

This creates `anki/<session name>_anki.txt`, a tab-separated file you can import in Anki with **File → Import**. Each saved context becomes one `Basic` card:

- **Front:** the context, with every occurrence of the target word replaced by `XXX1`, `XXX2`, ...
- **Back:** the lemma and the hidden forms, e.g. `morado (XXX1=morada)`

| Flag | Default | What it does |
|---|---|---|
| `--out-dir DIR` | `anki` | Folder for exported files. |
| `-o`, `--output FILE` | none | Exact output path (overrides `--out-dir`). |
| `--deck NAME` | none | Target Anki deck. |
| `--tags "a b"` | none | Space-separated tags added to all notes. |
| `--placeholder TEXT` | `XXX` | Prefix used to hide target words. |
| `--sort-by` | `count` | Card order: `count` (most frequent first), `alpha`, or `order` (session order). |

## Limitations

- Audio is processed in 30-second chunks, so there is a delay, and a word can be cut at a chunk boundary.
- The first and last `context_words // 2` words of a session are never counted.
- Contexts are lowercase and have no punctuation.
- Lemmatization is not perfect, especially with small spaCy models and messy transcriptions.
- Proper nouns are detected from capitalization only, so some may slip through.
- Music with vocals often produces little or no text, because speech detection filters it out.
- If you change the default output device (for example plugging in headphones) during a session, capture may stop and the script needs a restart.
- Languages written without spaces (Chinese, Japanese, Thai) are not split into words correctly.
- `catap` and Core Audio taps are young and thinly documented, so expect rough edges.

## Privacy

Everything is processed on your machine. Audio is not saved and not sent anywhere. Session files and Anki exports contain word counts, context snippets of what was said, ignored words and session settings. Make sure you are allowed to transcribe what you capture, for example calls with other people.