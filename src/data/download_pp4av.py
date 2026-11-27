"""Download the PP4AV dataset from Hugging Face Hub."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def download_pp4av(repo_id: str = "khaclinh/pp4av", output_dir: str = "data/raw/pp4av") -> Path:
    """Download PP4AV dataset snapshot into local raw data directory."""
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest),
    )
    print(f"Downloaded {repo_id} to {dest.resolve()}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download PP4AV dataset from Hugging Face.")
    parser.add_argument("--repo-id", default="khaclinh/pp4av")
    parser.add_argument("--output-dir", default="data/raw/pp4av")
    args = parser.parse_args()
    download_pp4av(repo_id=args.repo_id, output_dir=args.output_dir)

