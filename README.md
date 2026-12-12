# Word-tracker-for-flashcards

A macOS command-line tool that transcribes everything your Mac plays (system audio output) and tracks which words you hear within a target frequency range, together with the context they appear in. Handy for building flashcards from podcasts, videos and talks without cluttering your list with overly common words.

Transcription runs locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Audio is captured with [catap](https://pypi.org/project/catap/), which uses Apple's Core Audio taps, so no virtual audio driver is needed and your volume keys keep working.

## How it works

1. `catap` taps the system audio output and streams it to the script.
2. Audio is collected in 30-second chunks, silence is skipped, and each chunk is transcribed.
3. The text is split into lowercase words and fed into a sliding window of the last **N** words.
4. Each time the window is full, the word in the middle (`window[N // 2]`) is checked and tracked:
  - **`ignored`**: if the word is already in this set, it is skipped immediately.
  - **`counts`**: `word -> int`, incremented every time the word is the center word.
  - **`contexts`**: `word -> string`, the window text, stored once the count is higher than `--min-occurrences`. Each new occurrence overwrites it, so the latest context is always the one kept.
  - **Auto-pruning**: once a word's count exceeds `--max-occurrences`, it is deleted from both `counts` and `contexts` and added to `ignored` so common words aren't counted again.

## Requirements

- macOS 14.2 or newer
- Python 3.11 or newer

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install catap faster-whisper numpy scipy
```

The first run downloads the Whisper model.

## Permissions

The first capture asks for system audio recording permission for your terminal app. If it doesn't, enable it in **System Settings → Privacy & Security → Screen & System Audio Recording**, then fully restart the terminal. Without permission, macOS delivers silence.

## Usage

```bash
python tracker.py
```

Play something with speech and wait for text to appear (about every 30 seconds).

To stop, type **`q`** and press **Enter**, or press **Ctrl-C once**. The script then transcribes the audio collected since the last chunk, even if it is shorter than 30 seconds, and saves the session. Press Ctrl-C a second time to quit immediately, without transcribing the remaining audio.

```bash
python tracker.py --context-words 9 --min-occurrences 3   # 9-word context, save after 3rd occurrence
python tracker.py --max-occurrences 10                    # ignore words once seen more than 10 times
python tracker.py --model base                            # smaller, faster model
python tracker.py --language en --model small.en          # English audio
python tracker.py --language auto                         # detect language per chunk
python tracker.py --resume sessions/<file>.json           # continue from an earlier session
```

## Options

| Flag | Default | What it does |
|---|---|---|
| `--context-words N` | `15` | Number of surrounding words to capture as context. An odd number gives a true center with an equal number of words on each side. Larger values give longer contexts. |
| `--min-occurrences N` | `2` | Minimum times a word must appear before saving its context. A word's context is stored once its count is **higher** than this value (so with `2`, it is saved from the 3rd occurrence). Lower values save contexts sooner and for more words. |
| `--max-occurrences N` | `5` | Maximum times a word can appear before being removed. Once exceeded, the word is deleted from `counts` and `contexts` and added to the `ignored` list so high-frequency words are filtered out. |
| `--model NAME` | `small` | Whisper model size: `tiny`, `base`, `small`, `medium` (larger models are more accurate but slower). Add `.en` (for example `small.en`) for English-only versions, which are slightly more accurate for English but cannot transcribe other languages. Each model is downloaded on first use. |
| `--language CODE` | `es` | Language of the audio, as a code (`es`, `en`, `de`, `fr`, `pl`, ...). Use `auto` to let Whisper detect the language of each chunk. Setting the language explicitly is more reliable than `auto`. |
| `--out-dir DIR` | `sessions` | Folder where session files are written. It is created if it does not exist. |
| `--resume FILE` | none | Start from the `counts`, `contexts`, and `ignored` list of an earlier session file instead of starting empty. The sliding window itself is not saved, so it starts empty. |

Run `python tracker.py --help` to see the same list in the terminal.

## Output

Each run writes one file to `sessions/`, named with its start and end time:

```
sessions/session_2026-12-12_19-30-05_to_2026-12-12_19-52-41.json
```

While running, the file is named `..._running.json`. It is renamed when the script stops normally (`q` + Enter or Ctrl-C). If the process is killed, the file keeps the `_running` name and its end time stays `null`. Each file contains the session metadata (`start`, `end`, `model`, `language`, `context_words`, `min_occurrences`, `max_occurrences`), the `counts` map, the `contexts` map, and the `ignored` word list.

## Limitations

- Text appears in 30-second chunks, so there is a delay, and a word can be cut at a chunk boundary.
- The first and last `context_words // 2` words of a session are never counted as center words.
- Music with vocals often produces little or no text, because speech detection filters it out.
- If you change the default output device (for example plugging in headphones) during a session, capture may stop and the script needs a restart.
- Languages written without spaces (Chinese, Japanese, Thai) are not split into words correctly.
- `catap` and Core Audio taps are young and thinly documented, so expect rough edges.

## Privacy

Everything is processed on your machine. Audio is not saved and not sent anywhere. Only the word counts, contexts, and ignored words are written to disk. Make sure you are allowed to transcribe what you capture, for example calls with other people.