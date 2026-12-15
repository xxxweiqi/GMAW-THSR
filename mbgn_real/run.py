"""Local-only MBGN workflow. No synthetic fallback, no writes to source media."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import traceback
from source import ROOT, PACK, ROWS, read_csv, audit, save_csv, SPLITS


class Tee:
    def __init__(self, console, file):
        self.console, self.file = console, file

    def write(self, text):
        self.console.write(text)
        self.file.write(text)
        self.flush()

    def flush(self):
        self.console.flush()
        self.file.flush()


def signal_inventory(source, out):
    rows = []
    for r in read_csv(ROWS):
        p = source / r["channel_directory"] / (r["seam"] + ".txt")
        size = p.stat().st_size if p.is_file() else 0
        rows.append(dict(path=str(p), expected_lines=r["lines"], bytes=size,
                         archived_bytes=r["bytes"], present=size > 0))
    save_csv(out / "signals.csv", rows)
    missing = [r["path"] for r in rows if not r["present"]]
    print(f"Signal files: {len(rows)-len(missing)}/{len(rows)}")
    return missing


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path(r"F:\Data_GMAW"))
    p.add_argument("--crops",type=Path, help="Directory of prepared pool crops")
    p.add_argument("--clock",type=Path, help="Require documented DAQ markers instead of duration scaling")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--archived-audit", action="store_true")
    args = p.parse_args()
    mode = "archived" if args.archived_audit else ("audit" if args.audit else "suite")
    out = ROOT / "data/mbgn_runs" / (mode + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    log = (out / "run.log").open("w", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    print("Output:", out)
    try:
        if args.archived_audit:
            audit(None, out, archived=True, crop_dir=args.crops, clock_file=args.clock)
            return 0
        items, segments, images, summary = audit(args.source, out, crop_dir=args.crops, clock_file=args.clock)
        if summary["missing_daq_clocks"]:
            print("STOP: missing DAQ timestamps. See selection.csv and daq_clock_template.csv. No first-frame fallback.")
            return 2
        from gaps import export
        export(out)
        missing = signal_inventory(args.source, out)
        if missing or summary["missing_eligible_images"]:
            print("STOP: missing signal files or required crops. See required_crops.csv, gaps_by_weld.csv, missing_all_crops.csv and signals.csv.")
            return 2
        if any(set(summary["by_split"][s]) != {"Undercut", "Normal"} for s in SPLITS):
            print("STOP: an eligible split lacks a class. See selection.csv.")
            return 2
        if args.audit:
            print("Index checks passed. No training requested.")
            return 0
        sys.path.insert(0, str(PACK))
        sys.path.insert(0, str(PACK / "scripts"))
        import torch
        # This workstation's legacy GPU environment lacks pure Python dependencies.
        # Import torch first, keeping all compiled GPU packages in their native environment.
        if sys.version_info[:2] == (3, 8) and Path(sys.prefix).name == "pytorch":
            extra = Path(sys.prefix).parent / "d2l/Lib/site-packages"
            if extra.is_dir():
                sys.path.append(str(extra))
        from dataset import set_time_method
        set_time_method(summary["time_method"])
        from suite import run
        run(args.source, out, items, segments, images)
        print("Finished. See summary.csv.")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())


