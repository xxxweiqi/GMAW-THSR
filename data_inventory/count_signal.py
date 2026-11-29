"""Count records sequentially without decoding or copying whole waveforms."""
import csv
from scan import ROOT, OUT

with (OUT / "signal_lengths.csv").open("w", newline="", encoding="utf-8-sig") as dst:
    writer = csv.writer(dst)
    writer.writerow(["seam", "channel_directory", "lines", "bytes"])
    for base in (ROOT / "voltage", ROOT / "voltage/current"):
        for path in sorted(base.glob("LC*.txt")):
            lines = 0
            prev = b""
            size = 0
            with path.open("rb") as src:
                while block := src.read(8 * 1024 * 1024):
                    size += len(block)
                    lines += block.count(b"\n")
                    prev = block[-2:]
            writer.writerow([path.stem, base.relative_to(ROOT).as_posix(), lines + int(bool(prev) and not prev.endswith(b"\n")), size])
            dst.flush()

