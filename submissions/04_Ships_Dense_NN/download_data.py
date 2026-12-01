"""Download the public ShipsNet JSON; run from the assignment directory."""
from pathlib import Path
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile

URL = "https://www.kaggle.com/api/v1/datasets/download/rhammell/ships-in-satellite-imagery"


def main():
    target = Path(__file__).parent / "Data" / "shipsnet.json"
    if target.exists():
        print(f"Already present: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "shipsnet.zip"
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as dataset:
            matches = [n for n in dataset.namelist() if Path(n).name == "shipsnet.json"]
            if len(matches) != 1:
                raise ValueError("Expected exactly one shipsnet.json in the dataset archive")
            pending = target.with_suffix(".json.part")
            try:
                with dataset.open(matches[0]) as source, pending.open("wb") as output:
                    shutil.copyfileobj(source, output)
                with pending.open("rb") as downloaded:
                    digest = hashlib.file_digest(downloaded, "sha256").hexdigest()
                if digest != "13d8c15a8bc62f42fe2f75ec09d0136cf52014d7fb6b28fe8d40a5086fbfafe3":
                    raise ValueError("Dataset checksum differs from the validated assignment dataset")
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
    print(f"Downloaded: {target}")


if __name__ == "__main__":
    main()
