"""Download a ~20 MB prefix of TinyStories as the training corpus."""

import argparse
from pathlib import Path
from urllib.request import urlopen

URL = "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--megabytes", type=int, default=20)
    args = parser.parse_args()
    if args.megabytes < 1:
        parser.error("--megabytes must be positive")
    target = args.megabytes * 1_000_000
    output = ROOT / "data" / "input.txt"
    temporary = output.with_suffix(".download")
    request_size = target + 1_000_000
    from urllib.request import Request
    request = Request(URL, headers={"Range": f"bytes=0-{request_size - 1}"})
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as dest:
            remaining = request_size
            while remaining:
                chunk = response.read(min(1_000_000, remaining))
                if not chunk:
                    break
                dest.write(chunk)
                remaining -= len(chunk)
        raw = temporary.read_bytes()
        cut = raw.rfind(b"\n\n", 0, min(target, len(raw)))
        if cut < target // 2:
            raise RuntimeError("Downloaded text is too short or has no story boundary")
        text = raw[: cut + 2].decode("utf-8")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(output)
        print(f"Saved {len(text):,} characters to {output}")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
