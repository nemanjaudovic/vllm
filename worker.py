#!/usr/bin/env python3
"""Run the jobs of runs/<stage>/jobs.txt on several GPUs, one tune.py per GPU.

    python3 worker.py --stages prefill --gpus 0 1 2 3 4 5 6 7
    python3 worker.py --stages decode decode_batch --gpus 0-7
    python3 worker.py --status

Resumable: every job writes its points to runs/<stage>/points/<job>.jsonl and
is rerun with --reuse, so a crash, reboot or GPU hang loses at most the point
being timed. A job is done when it wrote its decision
(runs/<stage>/decisions/<job>.jsonl) and exited 0. Restart the same command to
continue; `touch runs/STOP` makes the workers exit after their current job.

tune.py exits 75 when a point hangs the GPU (its watchdog); the job is then
retried (the hung point is recorded and skipped). Other failures are retried
once, then marked failed (see runs/<stage>/logs/<job>.log).
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
HANG_RC = 75
MAX_HANG_RETRIES = 8
MAX_OTHER_RETRIES = 1
_print_lock = threading.Lock()
# (RDNA_TUNE_WIDE, RDNA_TUNE_MAX_WG) per arch: wide for the 96-CU gfx1100, a
# 64-CU-sized cap for RDNA4, the fork's own grid for the APUs (what their
# tables were tuned with).
GRID_BY_ARCH = {
    "gfx1100": ("1", "384"),
    "gfx1200": ("1", "256"),
    "gfx1201": ("1", "256"),
    "gfx1150": ("0", "64"),
    "gfx1151": ("0", "64"),
}


def log(msg: str) -> None:
    with _print_lock:
        print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def read_jobs(stage: str) -> list[tuple[str, str]]:
    path = RUNS / stage / "jobs.txt"
    if not path.exists():
        raise SystemExit(f"{path} missing: run plan.py first")
    return [tuple(line.split("\t", 1)) for line in path.read_text().splitlines() if line]


def state_dir(stage: str) -> Path:
    d = RUNS / stage / "state"
    d.mkdir(parents=True, exist_ok=True)
    return d


def job_state(stage: str, jid: str) -> dict:
    p = state_dir(stage) / f"{jid}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def set_state(stage: str, jid: str, **kw) -> None:
    p = state_dir(stage) / f"{jid}.json"
    st = job_state(stage, jid) | kw
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(st))
    os.replace(tmp, p)


def clear_stale_locks(stage: str) -> None:
    """Locks of processes that are gone (crash, reboot) on this host."""
    host = socket.gethostname()
    for lock in state_dir(stage).glob("*.lock"):
        try:
            owner = json.loads(lock.read_text())
        except Exception:  # noqa: BLE001
            lock.unlink(missing_ok=True)
            continue
        if owner.get("host") != host:
            continue
        try:
            os.kill(owner["pid"], 0)
        except OSError:
            lock.unlink(missing_ok=True)


def claim(stage: str, jid: str) -> bool:
    lock = state_dir(stage) / f"{jid}.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, json.dumps({"pid": os.getpid(), "host": socket.gethostname()}).encode())
    os.close(fd)
    return True


def release(stage: str, jid: str) -> None:
    (state_dir(stage) / f"{jid}.lock").unlink(missing_ok=True)


def run_job(stage: str, jid: str, cmd: str, gpu: str, python: str) -> int:
    d = RUNS / stage
    for sub in ("points", "decisions", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    args = cmd.split() + [
        "--points", str(d / "points" / f"{jid}.jsonl"),
        "--decisions", str(d / "decisions" / f"{jid}.jsonl"),
        "--reuse",
    ]
    if stage == "prefill_batch":
        # tune_prefill_batch records no points.
        args = [x for x in args if x != "--reuse"]
        i = args.index("--points")
        del args[i : i + 2]
    env = dict(os.environ, HIP_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1")
    # Table rows from this workspace's headers (tools/tables.py): new shapes
    # and applied rows without rebuilding vLLM.
    env.setdefault("RDNA_TABLES", "headers")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    with open(d / "logs" / f"{jid}.log", "a") as fh:
        fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} GPU {gpu}: {' '.join(args)}\n")
        fh.flush()
        return subprocess.run([python, "-u", *args], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def decided(stage: str, jid: str) -> bool:
    p = RUNS / stage / "decisions" / f"{jid}.jsonl"
    return p.exists() and p.stat().st_size > 0


def next_job(stage: str) -> tuple[str, str] | None:
    """Claim the first job not done, failed or running; the list is re-read
    each time, so jobs added to jobs.txt (plan.py) are picked up live."""
    for jid, cmd in read_jobs(stage):
        if job_state(stage, jid).get("status") in ("done", "failed"):
            continue
        if claim(stage, jid):
            return jid, cmd
    return None


def gpu_loop(stages: list[str], gpu: str, python: str) -> None:
    for stage in stages:
        while True:
            if (RUNS / "STOP").exists():
                log(f"GPU {gpu}: STOP file, exiting")
                return
            job = next_job(stage)
            if job is None:
                break
            jid, cmd = job
            st = job_state(stage, jid)
            try:
                hangs, others = st.get("hangs", 0), st.get("errors", 0)
                while True:
                    t0 = time.time()
                    log(f"GPU {gpu}: {stage}/{jid} start (hangs {hangs}, errors {others})")
                    rc = run_job(stage, jid, cmd, gpu, python)
                    dt = time.time() - t0
                    if rc == 0 and decided(stage, jid):
                        set_state(stage, jid, status="done", seconds=round(dt), gpu=gpu,
                                  finished=time.strftime("%Y-%m-%d %H:%M:%S"))
                        log(f"GPU {gpu}: {stage}/{jid} done in {dt / 60:.1f} min")
                        break
                    if rc == HANG_RC and hangs < MAX_HANG_RETRIES:
                        hangs += 1
                        set_state(stage, jid, hangs=hangs)
                        log(f"GPU {gpu}: {stage}/{jid} GPU hang (rc 75), retry {hangs}")
                        time.sleep(10)
                        continue
                    if rc != HANG_RC and others < MAX_OTHER_RETRIES:
                        others += 1
                        set_state(stage, jid, errors=others)
                        log(f"GPU {gpu}: {stage}/{jid} rc {rc}, retry")
                        continue
                    set_state(stage, jid, status="failed", rc=rc)
                    log(f"GPU {gpu}: {stage}/{jid} FAILED rc {rc}, see runs/{stage}/logs/{jid}.log")
                    break
            finally:
                release(stage, jid)
    log(f"GPU {gpu}: no jobs left")


def parse_gpus(items: list[str]) -> list[str]:
    out = []
    for it in items:
        for part in it.split(","):
            if "-" in part:
                lo, hi = map(int, part.split("-"))
                out += [str(g) for g in range(lo, hi + 1)]
            elif part:
                out.append(part)
    return out


def status() -> None:
    for stage in ("prefill", "decode", "decode_batch", "prefill_batch"):
        if not (RUNS / stage / "jobs.txt").exists():
            continue
        jobs = read_jobs(stage)
        sts = [job_state(stage, j) for j, _ in jobs]
        locks = {p.stem for p in state_dir(stage).glob("*.lock")}
        done = [s for s in sts if s.get("status") == "done"]
        failed = [j for (j, _), s in zip(jobs, sts) if s.get("status") == "failed"]
        secs = [s["seconds"] for s in done if "seconds" in s]
        avg = sum(secs) / len(secs) if secs else 0
        left = len(jobs) - len(done) - len(failed)
        print(
            f"{stage:<14} {len(done):>4}/{len(jobs)} done, {len(locks)} running, "
            f"{len(failed)} failed"
            + (f", avg {avg / 60:.1f} min/job, ~{left * avg / 3600:.1f} GPU-h left" if avg else "")
        )
        for j in failed:
            print(f"    failed: {j}")
        for j in sorted(locks):
            print(f"    running: {j}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", default=[])
    p.add_argument("--gpus", nargs="+", default=["0-7"], help="HIP indices: 0 1 2 or 0-7")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--status", action="store_true")
    a = p.parse_args()
    if a.status:
        status()
        return
    if not a.stages:
        raise SystemExit("--stages prefill | prefill_batch | decode | decode_batch")
    (RUNS / "STOP").unlink(missing_ok=True)
    for s in a.stages:
        read_jobs(s)
        clear_stale_locks(s)
    gpus = parse_gpus(a.gpus)
    # The decode search space per GPU family, unless set (keep it fixed for a
    # whole stage: resumed jobs reuse points by knob set).
    arch = subprocess.run(
        [a.python, "-c", "import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])"],
        env=dict(os.environ, HIP_VISIBLE_DEVICES=gpus[0]), capture_output=True, text=True,
    ).stdout.strip().splitlines()[-1:] or ["?"]
    wide, max_wg = GRID_BY_ARCH.get(arch[0], ("1", "384"))
    os.environ.setdefault("RDNA_TUNE_WIDE", wide)
    os.environ.setdefault("RDNA_TUNE_MAX_WG", max_wg)
    log(f"{arch[0]}: RDNA_TUNE_WIDE={os.environ['RDNA_TUNE_WIDE']} "
        f"RDNA_TUNE_MAX_WG={os.environ['RDNA_TUNE_MAX_WG']}")
    log(f"stages {a.stages} on GPUs {gpus}")
    threads = [threading.Thread(target=gpu_loop, args=(a.stages, g, a.python)) for g in gpus]
    for t in threads:
        t.start()
        time.sleep(20)  # stagger the first builds
    for t in threads:
        t.join()
    status()


if __name__ == "__main__":
    main()
