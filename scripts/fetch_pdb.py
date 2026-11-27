import sys
import urllib.request
from pathlib import Path

URL = "https://files.rcsb.org/download/{}.pdb"


def main(ids):
    out = Path(__file__).resolve().parents[1] / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for i in ids:
        i = i.upper()
        urllib.request.urlretrieve(URL.format(i), out / f"{i}.pdb")
        print("saved", out / f"{i}.pdb")


if __name__ == "__main__":
    main(sys.argv[1:] or ["1UBQ", "1PGA", "1VII"])
