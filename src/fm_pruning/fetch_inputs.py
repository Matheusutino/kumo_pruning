"""Download and verify the pinned Kumo classification checkpoints."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import shutil
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
KUMO_REPO_REV = "e002de699dfa986b39a1fd940e55629a2ad5eb3f"
CHECKPOINT_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
CHECKPOINT_SHA256 = {
    "small": "1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617",
    "medium": "70d6aee8fd13416300afead71a5145a40edb790952e2417d87f27b3f7e57793d",
    "large": "cc21484316949641cc3d65a7bb6c36cdea854cc569435755ff23b850018ec613",
}
DATA_SHA256 = {
    46913: "8e9fecb0a04af9e4c8d3c625c8cd1c173a15de655254ddaed480d77a9008d00a",
    46918: "bb071acb26470d6f7b6d0c8aa8fcfac7ced2d2172bee74f41fbbd82e4e84f31a",
    46963: "c7879d5e9acb671441ad4014ca09ebd40ef5b74edee740b31fbde7f593312a0a",
}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checkpoint_path(size):
    return ROOT / "checkpoints" / f"{size}-classifier.pt"


def fetch(url, path, expected):
    if path.exists() and sha256(path) == expected:
        print(f"Verified {path.relative_to(ROOT)}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output, 4 * 1024 * 1024)
    if sha256(temporary) != expected:
        raise ValueError(f"Unexpected SHA-256 for {temporary}")
    temporary.replace(path)
    print(f"Downloaded {path.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=CHECKPOINT_SHA256, action="append")
    for size in parser.parse_args().size or ("medium",):
        url = f"https://huggingface.co/nvidia/Kumo-Tabular/resolve/{CHECKPOINT_REVISION}/{size}/classifier.pt"
        fetch(url, checkpoint_path(size), CHECKPOINT_SHA256[size])
