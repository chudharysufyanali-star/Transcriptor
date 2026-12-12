#!/usr/bin/env python3
"""
Free video transcriber: paste a link from almost any platform
(YouTube, TikTok, Instagram, X/Twitter, Facebook, Vimeo, Reddit, etc.),
get the transcript, and have it copied to your clipboard.

Setup (one time):
    pip install yt-dlp faster-whisper pyperclip
    Install ffmpeg:  Windows: winget install ffmpeg
                     macOS:   brew install ffmpeg
                     Linux:   sudo apt install ffmpeg

Usage:
    python transcribe.py "https://youtube.com/watch?v=..."
    python transcribe.py "https://..." --model small --lang en
    python transcribe.py            (it will ask for the link)

Models (bigger = more accurate, slower): tiny, base, small, medium, large-v3
Everything runs locally and is free. No API keys needed.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import pyperclip
import yt_dlp
from faster_whisper import WhisperModel


def download_audio(url: str, out_dir: Path) -> Path:
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "128",
            }
        ],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = list(out_dir.glob("audio.*"))
    if not files:
        raise RuntimeError("Audio download failed.")
    return files[0]


def transcribe(audio_path: Path, model_size: str, lang: str | None) -> str:
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, info = model.transcribe(
        str(audio_path), language=lang, vad_filter=True
    )
    print(f"Detected language: {info.language}")
    return " ".join(seg.text.strip() for seg in segments).strip()


def main():
    parser = argparse.ArgumentParser(description="Transcribe a video from a link.")
    parser.add_argument("url", nargs="?", help="Video link (any platform)")
    parser.add_argument("--model", default="base", help="tiny/base/small/medium/large-v3")
    parser.add_argument("--lang", default=None, help="Language code, e.g. en, es (auto if omitted)")
    parser.add_argument("--out", default="transcript.txt", help="Also save to this file")
    args = parser.parse_args()

    url = args.url or input("Paste video link: ").strip()
    if not url:
        sys.exit("No link provided.")

    with tempfile.TemporaryDirectory() as tmp:
        print("Downloading audio...")
        audio = download_audio(url, Path(tmp))
        print(f"Transcribing with '{args.model}' model (first run downloads the model)...")
        text = transcribe(audio, args.model, args.lang)

    if not text:
        sys.exit("No speech detected.")

    Path(args.out).write_text(text, encoding="utf-8")
    pyperclip.copy(text)
    print(f"\nDone. Copied to clipboard and saved to {args.out}\n")
    print(text[:500] + ("..." if len(text) > 500 else ""))


if __name__ == "__main__":
    main()
