#!/usr/bin/env python3
"""
Transcribes everything your Mac plays (system audio output) and tracks word stats.
 
  catap (Core Audio tap) --buffers--> this script --> faster-whisper --> words
  words --> proper-noun filter, lemmatized & checked against Zipf range (wordfreq)
        --> sliding window of N words
            map 1 (counts):   lemma -> int
            map 2 (contexts): lemma -> {"text": str, "words": list[str]}
            ignored set:      set of lemmas
 
Requires macOS 14.2+, Python 3.11+, and:
  pip install catap faster-whisper numpy scipy simplemma wordfreq
"""
import argparse
import json
import math
import os
import queue
import re
import signal
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
 
import numpy as np
import simplemma
from catap import record_system_audio
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
from wordfreq import zipf_frequency
 
WHISPER_RATE = 16000
CHUNK_SECONDS = 30.0   # audio collected before each transcription
MIN_RMS = 0.002       # chunks quieter than this are treated as silence and skipped
 
 
# --------------------------------------------------------------------------- #
# Sliding window + the two hash maps + ignored set
# --------------------------------------------------------------------------- #
class WordWindow:
    def __init__(self, n, m=None, max_occurrences=None, lang="es", zipf_range=None):
        self.n = n                                  # window size
        self.m = m                                  # min threshold for context (None = save immediately)
        self.max_occurrences = max_occurrences      # max threshold before removal (None = no limit)
        self.lang = lang                            # language code for lemmatization/wordfreq
        self.zipf_range = zipf_range                # (min_zipf, max_zipf) or None
        self.window = deque(maxlen=n)               # stores (raw_word, lemma, is_proper) tuples
        self.counts = defaultdict(int)              # map 1: lemma -> int
        self.contexts = {}                          # map 2: lemma -> {"text": str, "words": list[str]}
        self.ignored = set()                        # lemmas ignored by Zipf range or max count
 
    def _to_lemma(self, word):
        if self.lang and self.lang != "auto":
            try:
                return simplemma.lemmatize(word, lang=self.lang).lower()
            except ValueError:
                pass
        return word
 
    def _is_in_zipf_range(self, lemma):
        if self.zipf_range is None or not self.lang or self.lang == "auto":
            return True
        min_z, max_z = self.zipf_range
        freq = zipf_frequency(lemma, self.lang)
        return min_z <= freq <= max_z
 
    def push(self, raw_word, is_proper=False):
        lemma = self._to_lemma(raw_word)
        self.window.append((raw_word, lemma, is_proper))
        if len(self.window) < self.n:
            return                                  # wait until the window is full
 
        _, center_lemma, center_is_proper = self.window[self.n // 2]
        if center_is_proper or center_lemma in self.ignored:
            return
 
        if not self._is_in_zipf_range(center_lemma):
            self.ignored.add(center_lemma)
            return
 
        self.counts[center_lemma] += 1
 
        if self.max_occurrences is not None and self.counts[center_lemma] > self.max_occurrences:
            del self.counts[center_lemma]
            self.contexts.pop(center_lemma, None)
            self.ignored.add(center_lemma)
            return
 
        if self.m is None or self.counts[center_lemma] > self.m:
            # Record the context snippet and every literal occurrence of the target lemma in order
            matched_words = [w for w, l, _ in self.window if l == center_lemma]
            self.contexts[center_lemma] = {
                "text": " ".join(w for w, _, _ in self.window),
                "words": matched_words,
            }
 
    def save(self, path, meta=None):
        tmp = path + ".tmp"                         # atomic write: never leaves a half file
        payload = {
            "meta": meta or {},
            "counts": self.counts,
            "contexts": self.contexts,
            "ignored": sorted(self.ignored),
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
 
    def load(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return
        self.ignored.update(data.get("ignored", []))
        for word, count in data.get("counts", {}).items():
            lemma = self._to_lemma(word)
            if lemma not in self.ignored:
                exceeds_max = (
                    self.max_occurrences is not None and count > self.max_occurrences
                )
                if exceeds_max or not self._is_in_zipf_range(lemma):
                    self.ignored.add(lemma)
                else:
                    self.counts[lemma] += count
        for word, ctx in data.get("contexts", {}).items():
            lemma = self._to_lemma(word)
            if lemma not in self.ignored and lemma in self.counts:
                if isinstance(ctx, dict):
                    if "words" in ctx:
                        self.contexts[lemma] = ctx
                    elif "word" in ctx:
                        self.contexts[lemma] = {
                            "text": ctx.get("text", ""),
                            "words": [ctx["word"]],
                        }
                else:
                    self.contexts[lemma] = {"text": ctx, "words": [word]}
 
 
def tokenize(text):
    """Yield (lowercase_word, is_proper_noun) tuples using sentence capitalization."""
    sentences = re.split(r'(?<=[.!?¿¡])\s+', text.strip())
    for sentence in sentences:
        words = re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", sentence)
        for idx, word in enumerate(words):
            is_proper = idx > 0 and word[0].isupper()
            yield word.lower(), is_proper
 
 
# --------------------------------------------------------------------------- #
# catap buffer handling
# --------------------------------------------------------------------------- #
_BYTES_ATTRS = ("data", "audio_data", "samples", "raw", "pcm", "bytes")
 
 
def buffer_to_mono_float32(buf):
    """Convert a catap AudioBuffer to a mono float32 numpy array.
 
    catap's docs say the callback gets an AudioBuffer with copied audio bytes, a
    frame count and a stream format, and that taps normally deliver float32.
    They don't name the bytes attribute, so we probe the likely names and fail
    with a clear message listing what the object really has.
    """
    raw = None
    for name in _BYTES_ATTRS:
        raw = getattr(buf, name, None)
        if raw is not None:
            break
    if raw is None:
        attrs = ", ".join(a for a in dir(buf) if not a.startswith("_"))
        raise RuntimeError(f"Don't know which AudioBuffer attribute holds the samples. "
                           f"Available: {attrs}")
    raw = bytes(raw)
    frames = buf.frame_count
    if not frames or not raw:
        return None
 
    bytes_per_frame = len(raw) // frames
    if bytes_per_frame == 4:                # float32 mono (what mono=True should give)
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if bytes_per_frame == 8:                # float32 stereo -> average channels
        return np.frombuffer(raw, dtype="<f4").reshape(-1, 2).mean(axis=1).astype(np.float32)
    if bytes_per_frame == 2:                # int16 mono
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    raise RuntimeError(f"Unexpected audio layout: {bytes_per_frame} bytes per frame")
 
 
def to_whisper_rate(audio, src_rate):
    if src_rate == WHISPER_RATE:
        return audio.astype(np.float32)
    g = math.gcd(WHISPER_RATE, src_rate)
    return resample_poly(audio, WHISPER_RATE // g, src_rate // g).astype(np.float32)
 
 
# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
 
PERMISSION_HINT = (
    "Only silence was captured. Allow your terminal app in System Settings > "
    "Privacy & Security > Screen & System Audio Recording, then fully restart the terminal."
)
 
 
def main():
    p = argparse.ArgumentParser(description="Transcribe Mac system audio and track words.")
    p.add_argument("--context-words", type=int, default=15,
                   help="number of surrounding words to capture as context")
    p.add_argument("--min-occurrences", type=int, default=None,
                   help="minimum times a word must appear before saving its context (default: save immediately)")
    p.add_argument("--max-occurrences", type=int, default=None,
                   help="remove and ignore words exceeding this count (default: no upper limit)")
    p.add_argument("--zipf-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                   help="keep only words whose Zipf frequency falls within [MIN, MAX] (0-8 scale, e.g. 1.0 3.6 for C1+)")
    p.add_argument("--model", default="small",
                   help="whisper model: tiny, base, small, medium (add .en for English-only)")
    p.add_argument("--language", default="es",
                   help="language code (es, en, de, ...), or 'auto' to detect per chunk")
    p.add_argument("--out-dir", default="sessions",
                   help="folder where each session's file is written")
    p.add_argument("--resume", metavar="FILE",
                   help="start from the counts/contexts of an earlier session file")
    args = p.parse_args()
 
    if args.context_words < 1:
        sys.exit("--context-words must be at least 1")
    if args.min_occurrences is not None and args.min_occurrences < 0:
        sys.exit("--min-occurrences must be at least 0")
    if args.max_occurrences is not None and args.max_occurrences < 1:
        sys.exit("--max-occurrences must be at least 1")
    if (
        args.min_occurrences is not None
        and args.max_occurrences is not None
        and args.min_occurrences >= args.max_occurrences
    ):
        sys.exit("--min-occurrences must be less than --max-occurrences")
    if args.zipf_range is not None:
        if args.zipf_range[0] > args.zipf_range[1]:
            sys.exit("--zipf-range MIN must be less than or equal to MAX")
        if args.language == "auto":
            sys.exit("--zipf-range requires a specific --language (cannot be 'auto')")
 
    tracker = WordWindow(
        args.context_words,
        args.min_occurrences,
        args.max_occurrences,
        lang=args.language,
        zipf_range=tuple(args.zipf_range) if args.zipf_range else None,
    )
    if args.resume:
        tracker.load(args.resume)           # every session otherwise starts empty
 
    print(f"Loading model {args.model} (first run downloads it)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
 
    q = queue.Queue()
    errors = []
 
    def on_buffer(buf):
        # Runs on catap's worker thread: keep it quick, never call session.stop() here.
        try:
            audio = buffer_to_mono_float32(buf)
            if audio is not None:
                q.put((int(buf.format.sample_rate), audio))
        except Exception as e:              # surface problems on the main thread
            errors.append(e)
            q.put(None)
 
    # Streaming-only capture of all system audio, mixed to mono, speakers unmuted.
    try:
        session = record_system_audio(on_buffer=on_buffer, mono=True)
    except TypeError:                       # in case output_path is a required positional
        session = record_system_audio(None, on_buffer=on_buffer, mono=True)
 
    language = None if args.language == "auto" else args.language
    pieces, buffered, rate = [], 0, None
    heard_sound, silent_chunks, hinted = False, 0, False
    min_flush_seconds = 1.0                 # don't transcribe less than this when stopping
 
    # One file per run. While running it is called session_<start>_running.json;
    # when the run ends it is renamed to session_<start>_to_<end>.json.
    os.makedirs(args.out_dir, exist_ok=True)
    stamp_fmt = "%Y-%m-%d_%H-%M-%S"
    start_dt = datetime.now().astimezone()
    stamp = start_dt.strftime(stamp_fmt)
    running_path = os.path.join(args.out_dir, f"session_{stamp}_running.json")
    meta = {
        "start": start_dt.isoformat(timespec="seconds"),
        "end": None,
        "model": args.model,
        "language": args.language,
        "context_words": args.context_words,
        "min_occurrences": args.min_occurrences,
        "max_occurrences": args.max_occurrences,
        "zipf_range": list(args.zipf_range) if args.zipf_range else None,
        "resumed_from": args.resume,
    }
 
    # --- graceful stop: type q + Enter, or press Ctrl-C once ------------------
    stop_requested = threading.Event()
    capture_stopped = False
 
    def begin_stop():
        if not stop_requested.is_set():
            stop_requested.set()
            print("\nStopping: transcribing the remaining audio... "
                  "(Ctrl-C again to quit immediately)")
 
    def on_sigint(signum, frame):
        if stop_requested.is_set():
            raise KeyboardInterrupt         # second Ctrl-C: quit right now
        begin_stop()
 
    signal.signal(signal.SIGINT, on_sigint)
 
    def watch_stdin():
        for line in sys.stdin:
            if line.strip().lower() in ("q", "quit", "exit", "stop"):
                begin_stop()
                return
 
    def stop_capture():
        nonlocal capture_stopped
        if capture_stopped:
            return
        capture_stopped = True
        try:
            session.stop()
        except Exception as e:
            print(f"(catap stop reported: {e})", file=sys.stderr)
 
    # --- transcribe one block of audio and feed the sliding window -------------
    def process(audio, audio_rate):
        nonlocal heard_sound, silent_chunks, hinted
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < MIN_RMS:
            if not heard_sound:
                silent_chunks += 1
                if silent_chunks == 2 and not hinted:
                    print("(still silent: is audio playing? If so, " + PERMISSION_HINT + ")",
                          file=sys.stderr)
                    hinted = True
            return
        heard_sound = True
 
        audio16k = to_whisper_rate(audio, audio_rate)
        t0 = time.time()
        segments, _ = model.transcribe(
            audio16k, language=language, vad_filter=True,
            condition_on_previous_text=False, beam_size=1)
        text = " ".join(s.text.strip() for s in segments).strip()
        elapsed = time.time() - t0
 
        if elapsed > len(audio16k) / WHISPER_RATE:
            print("  (warning: transcription is slower than real time; "
                  "use a smaller --model)", file=sys.stderr)
        if not text:
            return

        for word, is_proper in tokenize(text):
            tracker.push(word, is_proper=is_proper)
        tracker.save(running_path, meta)
 
    session.start()
    if sys.stdin.isatty():
        threading.Thread(target=watch_stdin, daemon=True).start()
    print("Listening to system audio... play something.")
    print("To stop: type q and press Enter, or press Ctrl-C once. "
          "The last partial chunk is transcribed before exiting.\n")
 
    try:
        while not stop_requested.is_set():
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                if getattr(session, "capture_failed", False):
                    print("Capture failed (device change, sleep/wake, or overflow). "
                          "Restart the script.", file=sys.stderr)
                    break
                continue
            if item is None:
                break
 
            rate, samples = item
            pieces.append(samples)
            buffered += len(samples)
            if buffered >= int(rate * CHUNK_SECONDS):
                process(np.concatenate(pieces), rate)
                pieces, buffered = [], 0
 
        # Leaving the loop: stop capturing, collect what was already delivered,
        # and transcribe whatever is left even though it is shorter than a full chunk.
        stop_capture()
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                break
            rate, samples = item
            pieces.append(samples)
            buffered += len(samples)
        if rate and buffered >= int(rate * min_flush_seconds):
            print(f"Transcribing the last {buffered / rate:.0f}s of audio...")
            process(np.concatenate(pieces), rate)
    except KeyboardInterrupt:
        pass
    finally:
        stop_capture()
        end_dt = datetime.now().astimezone()
        meta["end"] = end_dt.isoformat(timespec="seconds")
        final_path = os.path.join(
            args.out_dir, f"session_{stamp}_to_{end_dt.strftime(stamp_fmt)}.json")
        tracker.save(running_path, meta)
        os.replace(running_path, final_path)
 
    for e in errors:
        print(f"Error in audio callback: {e}", file=sys.stderr)
    if getattr(session, "captured_only_silence", False):
        print(PERMISSION_HINT, file=sys.stderr)

    print(f"\nSession saved to {final_path}")
 
 
if __name__ == "__main__":
    main()