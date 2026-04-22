from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx_whisper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    started_at = time.time()
    print(f"TRANSCRIBE_START model={args.model}", flush=True)
    result = mlx_whisper.transcribe(args.audio, path_or_hf_repo=args.model)
    text = result.get("text", "").strip()
    elapsed = time.time() - started_at

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text + "\n", encoding="utf-8")
    print(f"TRANSCRIBE_DONE seconds={elapsed:.2f} chars={len(text)}", flush=True)


if __name__ == "__main__":
    main()
