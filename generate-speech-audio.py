"""
Generate the Bengali and Hindi speech clips used by realtime-detection.py.

Windows ships no Bengali or Hindi voice, so every phrase the recogniser can
produce is rendered once with Microsoft's neural voices and stored under
speech-audio/<language>/. The app plays those clips offline - no internet is
needed while demoing, and there is no per-phrase latency.

Run it once, and again whenever the vocabulary changes:

    python generate-speech-audio.py

Options:
    --language bn|hi|all           which language to generate (default: all)
    --voice hi-IN-SwaraNeural      override the voice (with a single --language)
    --list-voices                  show the available Bengali and Hindi voices
    --force                        re-generate clips that already exist
"""

import argparse
import asyncio
import importlib.util
import io
import json
import os
import re
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
AUDIO_ROOT = os.path.join(PROJECT_ROOT, "speech-audio")
DEFAULT_VOICES = {"bn": "bn-IN-TanishaaNeural", "hi": "hi-IN-SwaraNeural"}
LANGUAGE_NAMES = {"bn": "Bengali", "hi": "Hindi"}


def load_app():
    """Import realtime-detection.py so the vocabulary has a single source."""
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    path = os.path.join(PROJECT_ROOT, "realtime-detection.py")
    spec = importlib.util.spec_from_file_location("isl_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect_phrases(app, language):
    """Every English label the app can recognise -> the text to speak."""
    phrases = {}
    for english in app.BENGALI_WORDS:
        phrases[english] = app.speech_text_for(english, language)
    for digit in app.BENGALI_NUMERALS:
        phrases[digit] = app.speech_text_for(digit, language)
    for letter in app.BENGALI_LETTERS:
        phrases[letter] = app.speech_text_for(letter, language)
    return {k: v for k, v in phrases.items() if v}


def slug_for(label):
    """File-safe, readable name for a label."""
    text = label.strip()
    if len(text) == 1 and text.isdigit():
        return f"digit_{text}"
    if len(text) == 1 and text.isalpha():
        return f"letter_{text.lower()}"
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "phrase"


async def list_voices():
    import edge_tts
    voices = await edge_tts.list_voices()
    for language in ("bn", "hi"):
        print(f"{LANGUAGE_NAMES[language]} voices:")
        for voice in voices:
            if voice["Locale"].startswith(language):
                marker = "  <- default" if voice["ShortName"] == DEFAULT_VOICES[language] else ""
                print(f"  {voice['ShortName']:<26} {voice['Gender']:<7} "
                      f"{voice['Locale']}{marker}")
        print()


async def synthesise(text, voice, out_path):
    import edge_tts
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(out_path)
    return os.path.getsize(out_path)


async def generate_language(app, language, voice, force):
    phrases = collect_phrases(app, language)
    audio_dir = os.path.join(AUDIO_ROOT, language)
    os.makedirs(audio_dir, exist_ok=True)

    print(f"\n=== {LANGUAGE_NAMES[language]} ===")
    print(f"Voice:   {voice}")
    print(f"Output:  {audio_dir}")
    print(f"Phrases: {len(phrases)}\n")

    clips = {}
    made = skipped = failed = 0

    for label, text in sorted(phrases.items()):
        filename = slug_for(label) + ".mp3"
        out_path = os.path.join(audio_dir, filename)
        clips[label] = filename

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0 and not force:
            skipped += 1
            continue

        try:
            size = await synthesise(text, voice, out_path)
            made += 1
            print(f"  [{made + skipped + failed:>2}/{len(phrases)}] {label:<20} "
                  f"{text:<26} {filename}  ({size // 1024} KB)")
        except Exception as e:
            failed += 1
            clips.pop(label, None)
            print(f"  !! {label!r} failed: {e}")

    index_path = os.path.join(audio_dir, "index.json")
    with io.open(index_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"language": language, "voice": voice, "clips": clips},
                  fh, ensure_ascii=False, indent=2)

    print(f"\n  Generated {made}, reused {skipped}, failed {failed}.")
    print(f"  Index written to {index_path}")
    return failed


async def generate(languages, voice_override, force):
    app = load_app()
    total_failed = 0
    for language in languages:
        voice = voice_override or DEFAULT_VOICES[language]
        total_failed += await generate_language(app, language, voice, force)
    if total_failed:
        print("\nRe-run to retry the failed phrases (an internet connection is needed).")


def main():
    parser = argparse.ArgumentParser(description="Generate Bengali and Hindi speech clips.")
    parser.add_argument("--language", default="all", choices=["bn", "hi", "all"],
                        help="which language to generate (default: all)")
    parser.add_argument("--voice", default=None,
                        help="override the neural voice (use with a single --language)")
    parser.add_argument("--list-voices", action="store_true",
                        help="list the Bengali and Hindi voices and exit")
    parser.add_argument("--force", action="store_true", help="re-generate existing clips")
    args = parser.parse_args()

    try:
        import edge_tts  # noqa: F401
    except ImportError:
        print("edge-tts is not installed. Install it once with:\n"
              "    .\\.venv\\Scripts\\python -m pip install edge-tts")
        raise SystemExit(1)

    if args.list_voices:
        asyncio.run(list_voices())
        return

    languages = ["bn", "hi"] if args.language == "all" else [args.language]
    if args.voice and len(languages) > 1:
        print("--voice applies to one language; add --language bn or --language hi.")
        raise SystemExit(1)

    asyncio.run(generate(languages, args.voice, args.force))


if __name__ == "__main__":
    main()
