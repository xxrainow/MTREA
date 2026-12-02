"""A stand-in GPU job for tests/test_host_gpu_lock.py that runs on any OS.

    launch <job_id> <logs_dir> <release_file>   start a detached sleeper, print its PID
    sleep  <job_id> <logs_dir> <release_file>   wait for release_file, then write <job_id>.exit

Like the ssh executor's `setsid nohup ... & echo $!`: the launcher returns at
once, the sleeper outlives it, and the job id is in the sleeper's command line.
"""

import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    mode, job_id, logs, release = sys.argv[1:5]
    if mode == "launch":
        flags = {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
        proc = subprocess.Popen([sys.executable, __file__, "sleep", job_id, logs, release],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                **flags)
        print(proc.pid)
        return
    deadline = time.monotonic() + 60
    while not Path(release).exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    exit_file = Path(logs) / f"{job_id}.exit"
    exit_file.with_name(exit_file.name + ".tmp").write_text("0\n")
    os.replace(exit_file.with_name(exit_file.name + ".tmp"), exit_file)


if __name__ == "__main__":
    main()
