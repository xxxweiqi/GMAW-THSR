"""Single local entry for preparation plus training. A second click cannot start another job."""
import os,sys
from pathlib import Path
from contextlib import contextmanager

@contextmanager
def exclusive(path):
    with path.open("a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            try:
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                raise RuntimeError("Thermal-MBGN already running. Open dashboard.html")
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

if __name__=="__main__":
    import runner
    from prepare import prepare,DATA
    DATA.mkdir(exist_ok=True,parents=True)
    if "--help" in sys.argv:
        runner.main()
    with exclusive(DATA/"run.lock"):
        if "--prepare" in sys.argv:
            sys.argv.remove("--prepare")
            prepare(Path("F:/Data_GMAW"),download=True)
        runner.main()

