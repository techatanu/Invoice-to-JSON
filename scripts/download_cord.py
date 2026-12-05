"""Download CORD v2 (CC BY 4.0) parquet files into data/cord/ (git-ignored).

Usage: uv run python scripts/download_cord.py
"""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "naver-clova-ix/cord-v2"
DEST = Path(__file__).resolve().parent.parent / "data" / "cord"


def main() -> None:
    path = snapshot_download(REPO, repo_type="dataset", local_dir=DEST,
                             allow_patterns=["data/*.parquet", "README.md"])
    files = sorted(Path(path, "data").glob("*.parquet"))
    print(f"{len(files)} parquet files in {Path(path, 'data')}")


if __name__ == "__main__":
    main()
