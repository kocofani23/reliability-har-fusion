"""Download and extract the UCI HAR dataset into data/raw/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_har
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DEST = Path("data/raw")
ZIP = DEST / "uci_har.zip"
EXTRACTED = DEST / "UCI HAR Dataset"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)

    if EXTRACTED.exists() and not args.force:
        print(f"Already extracted at {EXTRACTED}. Use --force to re-download.")
        return

    if not ZIP.exists() or args.force:
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, ZIP)
        print(f"Saved {ZIP.stat().st_size / 1e6:.1f} MB to {ZIP}")

    print(f"Extracting to {DEST} ...")
    with zipfile.ZipFile(ZIP) as zf:
        zf.extractall(DEST)

    # The UCI archive nests the payload inside an inner zip.
    inner = DEST / "UCI HAR Dataset.zip"
    if inner.exists():
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(DEST)
        inner.unlink()

    # Some mirrors put the folder one level down; flatten if needed.
    candidates = list(DEST.rglob("UCI HAR Dataset"))
    for c in candidates:
        if c != EXTRACTED and c.is_dir():
            if EXTRACTED.exists():
                shutil.rmtree(EXTRACTED)
            shutil.move(str(c), str(EXTRACTED))
            break

    assert (EXTRACTED / "train" / "Inertial Signals").exists(), "Extraction failed"
    print(f"Done. Dataset at: {EXTRACTED}")


if __name__ == "__main__":
    main()