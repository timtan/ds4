#!/usr/bin/env python3
"""ds4-server reopens a dead listening socket and never spins (no model, ~8 s).

    test_server_listener.py <binary>                       the current source must pass
    test_server_listener.py <binary> --known-bad old       built from the source before the fix:
                                                           refused connects and ~100 % CPU
    test_server_listener.py <binary> --known-bad leak      built from the first fix, which kept the
                                                           defunct socket open: fds must leak,
                                                           or the old socket holds the port; and
                                                           EMFILE counted towards reopening
    test_server_listener.py <binary> --known-bad no-wait   the backoff does not sleep: the CPU limit must fail

CPU is a share of what a busy loop running at the same time gets, so a loaded
machine neither hides a spin nor fails a good build.
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

DEFUNCT = ["defunct"] if sys.platform == "darwin" else []      # needs the XNU call
MODES = ["dead", *DEFUNCT, "ebadf", "held", "stop", "term", "aborted", "mixed", "emfile", "notsock", "relapse"]
CPU_MAX = 10.0      # % of a busy loop
RECOVER_MAX = 2.0   # s
CPU_SPIN = 50.0     # % of a busy loop: a known-bad build spins


def run(binary, mode):
    with tempfile.TemporaryFile("w+", errors="replace") as log:    # a pipe would slow a spinning server down
        p = subprocess.run([binary, mode], stdout=subprocess.PIPE, stderr=log, text=True, timeout=60)
        log.seek(0)
        err = log.read()
    if p.returncode != 0 or not p.stdout.strip():
        return {"mode": mode, "crash": p.returncode, "stderr": err[-600:]}
    r = json.loads(p.stdout.splitlines()[-1])
    r["log_failed"] = err.count("accept failed")
    r["log_reopened"] = err.count("listener reopened")
    return r


def problems(r):
    if "crash" in r:
        return [f"crash {r['crash']}: {r['stderr']}"]
    m, bad = r["mode"], []

    def need(ok, what):
        if not ok:
            bad.append(what)

    need(r["cpu"] < CPU_MAX, f"cpu {r['cpu']} %")
    need(r["log_failed"] <= (20 if m in ("defunct", "ebadf") else 5), f"{r['log_failed']} 'accept failed' lines")
    need(r["inflight"] == 200, "a connection accepted before the fault was lost")
    need(r["rc"] == 0 and 0 <= r["exit_sec"] < RECOVER_MAX, "did not stop")
    need(r["stop_again"] == -1, "request_stop after the end is not -1")
    if m != "term":
        need(r["stop_rc"] == 0, "request_stop while running is not 0")
    if m in ("dead", "defunct", "ebadf", "aborted", "mixed", "emfile", "notsock"):
        need(0 <= r["recovered"] < RECOVER_MAX, f"recovered {r['recovered']}")
        need(r["log_reopened"] == {"emfile": 0, "mixed": 0, "defunct": 10, "ebadf": 10}.get(m, 1), f"reopened {r['log_reopened']} times")
    if m in ("held", "relapse"):
        need(0 <= r["released"] < RECOVER_MAX, f"recovered {r['released']} after the fault ended")
    if m in ("emfile", "mixed"):
        need(r["listens"] == 1, "EMFILE must not reopen the listener or count towards it")
    if m in ("defunct", "ebadf"):
        need(r["leaked"] == 0, f"{r['leaked']} fds leaked in 10 rounds")
    if m == "aborted":
        need(r["second"] == 1, "one ECONNABORTED must not reopen the listener")
    if m == "notsock":
        need(r["squat_ok"] == 1, "closed an fd that was no longer the listener")
    if m == "stop":
        need(r["second"] == 1, "a second main() in the process does not serve")
    return bad


def main():
    binary = sys.argv[1]
    known_bad = sys.argv[3] if sys.argv[2:3] == ["--known-bad"] else None
    modes = {None: MODES, "old": ["dead", *DEFUNCT, "held"], "leak": [*DEFUNCT, "ebadf", "mixed"], "no-wait": ["held", "relapse"]}[known_bad]
    with ThreadPoolExecutor(len(modes) + 1) as ex:
        spin = ex.submit(subprocess.check_output, [binary, "spin"], text=True)
        results = list(ex.map(lambda m: run(binary, m), modes))
    ref = float(spin.result())
    for r in results:
        if "cpu" in r:
            r["cpu_raw"], r["cpu"] = r["cpu"], round(100 * r["cpu"] / ref, 1)
    print(f"busy loop: {ref} % of a core")
    ok = True
    for r in results:
        bad = problems(r)
        if known_bad is None:
            good = not bad
        elif known_bad == "old":     # the reported failure itself, not just any failure
            good = r.get("cpu", 0) > CPU_SPIN and (
                r["mode"] == "held" or (r["recovered"] == -1 and r["refused"] == r["tries"] > 0))
        elif r["mode"] == "defunct":     # leak: it recovers, but every round leaves one fd open
            good = r.get("leaked") == 10 and r["recovered"] >= 0
        elif r["mode"] == "mixed":       # it counted EMFILE and reopened a healthy listener
            good = r.get("listens") == 2 and r["log_reopened"] == 1
        elif known_bad == "leak":        # ebadf: the live socket it kept open holds the port
            good = r.get("recovered") == -1
        else:
            good = any(b.startswith("cpu ") for b in bad)
        ok &= good
        print("PASS" if good else "FAIL", known_bad or "", json.dumps(r), "; ".join(bad))
    print(f"test_server_listener{' known-bad ' + known_bad if known_bad else ''}: {'ok' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
