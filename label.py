"""
Batch Label Music Files
========================
Scan a folder of audio files, extract features, compute Valence/Arousal,
and output a music_list.json you can use with the main app.

Usage:
    python label_music.py /path/to/music/folder -o music_list.json
"""

import argparse
import json
import os
import sys

import numpy as np
import librosa

# Reuse the core functions from main
sys.path.insert(0, os.path.dirname(__file__))
from main import extract_features, features_to_valence_arousal, get_quadrant_label

SUPPORTED_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}


def scan_folder(folder: str) -> list:
    files = []
    for fname in sorted(os.listdir(folder)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in SUPPORTED_EXT:
            files.append(os.path.join(folder, fname))
    return files


def label_file(filepath: str, sr: int = 22050, duration: float = 30.0) -> dict:
    """Load an audio file, extract features, compute V/A."""
    # Load only first `duration` seconds for speed
    audio, sr = librosa.load(filepath, sr=sr, duration=duration, mono=True)
    features = extract_features(audio, sr)
    valence, arousal = features_to_valence_arousal(features)

    basename = os.path.splitext(os.path.basename(filepath))[0]
    # Try to parse "Artist - Title" format
    if " - " in basename:
        artist, title = basename.split(" - ", 1)
    else:
        artist = "Unknown"
        title = basename

    return {
        "title": title.strip(),
        "artist": artist.strip(),
        "valence": round(valence, 3),
        "arousal": round(arousal, 3),
        "genre": "",
        "file": filepath,
    }


def main():
    parser = argparse.ArgumentParser(description="Batch label music files with Valence/Arousal")
    parser.add_argument("folder", help="Folder containing audio files")
    parser.add_argument("-o", "--output", default="music_list.json", help="Output JSON path")
    parser.add_argument("--duration", type=float, default=30.0,
                        help="Seconds of audio to analyze per file (default: 30)")
    args = parser.parse_args()

    files = scan_folder(args.folder)
    if not files:
        print(f"No audio files found in {args.folder}")
        sys.exit(1)

    print(f"Found {len(files)} audio files. Labeling...")
    results = []
    for i, fp in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {os.path.basename(fp)} ... ", end="", flush=True)
        try:
            entry = label_file(fp, duration=args.duration)
            quad = get_quadrant_label(entry["valence"], entry["arousal"])
            print(f"V={entry['valence']:+.3f} A={entry['arousal']:+.3f}  {quad}")
            results.append(entry)
        except Exception as e:
            print(f"FAILED: {e}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"\nDone! Wrote {len(results)} entries to {args.output}")


if __name__ == "__main__":
    main()
