"""Download official BANKING77 files and verify published source checksums."""

import hashlib
import urllib.request
from src.utils.config import ROOT

BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
HASHES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}


def download():
    """Download without silently changing dataset versions."""
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    for f, h in HASHES.items():
        p = folder / f
        if not p.exists():
            urllib.request.urlretrieve(BASE + f, p)
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise ValueError(f"SHA-256 mismatch: {f}")


if __name__ == "__main__":
    download()
