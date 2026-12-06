"""Download the immutable archive referenced by the official WILDS loader."""
import tarfile
import urllib.request
from pathlib import Path

from .common import ROOT, read_json, save_json, sha256

URL = "https://huggingface.co/datasets/pangwei/wilds-waterbirds/resolve/9df26fc8b17c3e54650b0ee634ab2d7804c638f1/waterbirds_v1.0.tar.gz"
EXPECTED_BYTES = 489289072


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream.getmembers():
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination) or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsafe archive entry: {member.name}")
        stream.extractall(destination, filter="data")


def main():
    archive = ROOT / "data/waterbirds_v1.0.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        request = urllib.request.Request(URL, headers={"User-Agent": "LearningWhenToThink/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            count, last = 0, 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                count += len(chunk)
                if count - last >= 32 * 1024 * 1024:
                    print(f"Downloaded {count / 1e6:.0f} MB", flush=True)
                    last = count
        if partial.stat().st_size != EXPECTED_BYTES:
            raise ValueError("Archive size differs from the pinned official download")
        partial.replace(archive)
    if archive.stat().st_size != EXPECTED_BYTES:
        raise ValueError("Existing archive has an unexpected size")
    destination = ROOT / "data/raw"
    marker = destination / ".extracted.json"
    digest = sha256(archive)
    if marker.exists() and read_json(marker)["archive_sha256"] != digest:
        raise ValueError("Extraction marker does not match downloaded archive")
    if not marker.exists():
        safe_extract(archive, destination)
        save_json(marker, {"archive_sha256": digest})
    save_json(ROOT / "reports/data_source.json", {
        "url": URL, "bytes": archive.stat().st_size, "sha256": digest,
        "source": "Official WILDS Waterbirds v1.0 loader; immutable Hugging Face revision",
        "license_note": "Non-commercial research and educational use; data not redistributed",
    })
    print("Dataset downloaded and extracted", flush=True)


if __name__ == "__main__":
    main()
