"""Isolated, local-files-only training entry point. Invoke Python with -I -S -B."""
import os
import sys
if not (sys.flags.isolated and sys.flags.no_site):
    raise SystemExit("Use -I -S for the offline training entry point.")

def local_only(event, args):
    if event.startswith('socket.') or event in {
        'subprocess.Popen','os.system','os.startfile','os.exec','os.spawn','os.posix_spawn'
    }:
        raise PermissionError("Offline training blocked "+event)

sys.addaudithook(local_only)
os.environ.update(PYTHONNOUSERSITE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",
                  DOTNET_CLI_TELEMETRY_OPTOUT="1",VSCMD_SKIP_SENDTELEMETRY="1",
                  POWERSHELL_TELEMETRY_OPTOUT="1",DO_NOT_TRACK="1")
from pathlib import Path
here=Path(__file__).absolute().parent
# Load the existing local environment without site startup scripts or .pth files.
sys.path[:0]=[str(here),str(Path(sys.prefix)/"Lib/site-packages")]
import runner_v2 as runner
from engine_v2 import check_ready,pretrain,exclusive,DATA
if __name__=="__main__":
    with exclusive(DATA/"v2.lock"):
        check_ready()
        if not pretrain():
            raise FileNotFoundError("Verified local ResNet-18 weights are required")
        print("Local images, cache and ImageNet weights verified. Python networking and child processes disabled.",flush=True)
        runner.main()
