"""Index file metadata without copying source data."""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"F:\Data_GMAW")
OUT = Path(__file__).resolve().parent
SEAM = re.compile(r"LC\d{10}", re.I)


def scan():
    if not ROOT.is_dir():
        raise FileNotFoundError(ROOT)
    types = defaultdict(lambda: [0, 0])
    with (OUT / "file_inventory.csv").open("w", encoding="utf-8-sig", newline="") as inv, (
        OUT / "directory_tree.txt"
    ).open("w", encoding="utf-8") as tree:
        writer = csv.writer(inv)
        writer.writerow(["relative_path", "extension", "bytes", "seam_id_candidate"])
        stack = [ROOT]
        while stack:
            directory = stack.pop()
            dirs = []
            files = size = 0
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_symlink() or (entry.stat(follow_symlinks=False).st_file_attributes & 1024):
                        raise RuntimeError(f"Review reparse point: {path}")
                    if entry.is_dir():
                        dirs.append(path)
                        continue
                    rel = path.relative_to(ROOT).as_posix()
                    ext = path.suffix.lower()
                    length = entry.stat().st_size
                    writer.writerow([rel, ext, length, "|".join(sorted(set(SEAM.findall(rel))))])
                    files += 1
                    size += length
                    types[ext][0] += 1
                    types[ext][1] += length
            tree.write(f"{directory.relative_to(ROOT).as_posix()}\t{files} direct files\t{size} direct bytes\n")
            stack.extend(sorted(dirs, reverse=True))
    with (OUT / "file_type_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["extension", "files", "bytes"])
        for ext, totals in sorted(types.items()):
            writer.writerow([ext, *totals])


if __name__ == "__main__":
    scan()

