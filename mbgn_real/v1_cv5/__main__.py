"""Build a new output or independently verify an existing export. Never trains."""
from argparse import ArgumentParser
from pathlib import Path

from .prepare import DST, HERE, prepare, dump, sha
from .export import export
from .audit import audit, hashes, read
from .replay import replay


def document(out):
    dump(out/"code_hashes.json",{p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file()})
    template = (HERE/"README.md").read_text(encoding="utf8")
    a = read(out/"event_coverage.csv")
    lines = []
    for j,g in enumerate("ABCDE",1):
        row = a[(a.fold==j)&(a.split=="val")].iloc[0]
        train = a[(a.fold==j)&(a.split=="train")].iloc[0]
        lines.append(f"| {j} | {g} | {train.represented} | {row.represented} | {row.raw_events} | "
                     f"{row.full_raw} | {row.partial_raw} | {row.missing_raw} |")
    template = template.replace("<!--folds-->","\n".join(lines))
    (out/"README.md").write_text(template,encoding="utf8")
    hashes(out,write=True)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["build","check","replay"])
    ap.add_argument("--out",type=Path,default=DST)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.action=="build":
        out.mkdir(parents=True,exist_ok=False)
        prepare(out)
        export(out)
        audit(out,write=True)
        dump(out/"replay.json",replay(out))
        document(out)
    else:
        hashes(out)
        audit(out)
        if args.action=="replay":
            print(replay(out))


if __name__=="__main__":
    main()
