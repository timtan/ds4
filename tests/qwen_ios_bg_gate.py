#!/usr/bin/env python3
"""qwen_ios background gate, Mac (Metal) integration test.

The app calls ds4_server_app_state(1) on resign active and (2) on
didEnterBackground; iOS refuses GPU work from the background.  From state 2 on
ds4 must commit no command buffer (ds4_gpu_qwen_ios_set_app_state, the gate in
ds4_metal.m).  This drives a real ds4-server through the same lifecycle with
DS4_TEST_APP_BG=sig,<ms> (SIGUSR1 = state 1 -> 2 -> persist -> test cap -> 0)
and DS4_QWEN_IOS_DEBUG_BG_SUBMIT=1 (ds4 logs per background period
"background submit (until active): commits=C refused=R exempt=X").

Baseline: a fresh server (no lifecycle) answers every prompt greedily.
Gate server (one process, the cases in order, each in its own background
period):
  prefill  main-slot prefill of a long prompt, backgrounded mid-prefill:
           503 "app in background", C == 0, R >= 1 (the gate was hit), then the
           same request in the foreground == baseline.
  decode   main decode (stream), backgrounded after a few tokens: finish
           "background", C == 0, then the request again == baseline.
  helper   "ds4_slot": 1 prefill on an on-demand helper, backgrounded
           mid-prefill: 503, the helper ends ("the app left the foreground"),
           its cap restore is deferred (no "Metal synchronize failed", no
           "cache cap ... failed"), C == 0, R >= 1, then the helper request
           again == baseline.
  capshrink a cap below the current one requested + applied in the
           background (as the helper end does): applied there, C == 0.
  capgrow  a lift requested + applied in the background: deferred
           ("deferred: app in background"), C == 0, applied once active.
Known-bad (--known-bad): the same prefill / decode cases with
DS4_QWEN_IOS_BG_GATE=0 must FAIL (C > 0 in at least one).

Refused-batch save (--bgfail): DS4_TEST_QWEN_IOS_BG_FAIL=1 (every buffer
fails while inactive / background, as iOS) + DS4_TEST_APP_BG_INACTIVE_MS
(inactive for a while before the background) + --kv-disk-dir: a completed
turn, then a long second turn backgrounded mid-prefill (its batches are refused
while inactive) -> persist; kill -9; a fresh process on the same KV dir answers
turn 2 == baseline (the saved entry, if any, must not hold positions whose GPU
work failed).  With the background chunk save, turn 2 fails in its first chunk
and the session kept is turn 1's live session: then the new entry must equal
(payload bytes) a plain background save of turn 1's live session in a fresh
process, and turn 2 from it == turn 2 from that reference store.  Then one byte range of the saved payload is corrupted: the next
fresh process must reject it or answer differently (the comparison catches a
bad entry).  Turn 2, refused while only inactive, must be answered 503 "app
in background" (a lifecycle stop, not 500 "prefill failed").  Known-bad
(bgfail-active): the same failing buffers with the app state left at 0
(DS4_TEST_APP_BG_STAY_ACTIVE=1, a foreground fault) must still get 500.

Background chunk save (--chunksave): a long prompt (11 chunks of 512) is
backgrounded after chunk k completed, mid chunk k+1 (SIGUSR1; "gate": refused
by the gate, "bgfail": DS4_TEST_QWEN_IOS_BG_FAIL=1 + inactive 600 ms, the
chunk's buffers fail).  The engine must roll that chunk back and the server
keep the session at exactly k*512 tokens ("session kept at N"), answer 503,
and the background KV save store N tokens.  The same prompt again in the same
process (resumed from N) and in a fresh process on a copy of the store (log:
"kv cache hit ... tokens=N") must answer == a fresh process without kv-disk.
Known-bad (each must FAIL that check): DS4_TEST_QWEN_IOS_BG_CHUNK_SAVE_BAD=1
(half-processed chunk kept: stored length != k*512), =state (recurrent state
not rolled back: different answer), DS4_QWEN_IOS_BG_CHUNK_SAVE=0 (switch off:
nothing kept, no load at k*512).

Handshake-2 slot leak (--hsleak [--hsleak-iters N]): DS4_QWEN4_DECODE_BORROW=0
(the app turns lending off under memory pressure; lending hides the leak),
DS4_QWEN_IOS_CACHE_AUDIT=1.  N times: a streamed decode backgrounded after a
few tokens (inactive 300 ms, then state 2: the gate refuses the step's flush,
as on iOS; the session is dropped), a cap shrink applied idle after that job
(DS4_QWEN_IOS_TEST_IDLE_CAPS: 1069..3282 experts, lifted again after the next
turn), then a fresh turn.  Every fresh turn must answer (200, stop/length) and
every cache audit after a job must show lost 0 / standalone 0.  Known-bad
DS4_TEST_QWEN_IOS_EXPERT_SLOT_LEAK=1 (a MoE load that failed mid-way loses its
reserved slots, the bug behind "Qwen4 handshake2: layer L expert service
failed" + "mtp: verify failed" on the first turn after such a background stop)
must fail within N.  Then the recovery: DS4_TEST_QWEN4_HS2_FAIL_AT fails one
foreground handshake-2 job: that request fails, the next two answer and a cap
apply works; known-bad DS4_TEST_QWEN4_HS_STICKY_FAIL=1 (the failure kept for
good) must fail the next request.

Background decode keep (--decodekeep): a ~730-token prompt, greedy streamed
decode, the app enters the background mid-decode.  Points (test hook
DS4_TEST_QWEN_IOS_BG_DECODE, inactive first as the app's resign-active, so the
hs2 handshakes are off): mid-verify of a cycle whose verify accepts / rejects
(picked from an uninterrupted run's DS4_QWEN4_SPEC_TRACE), the first commit
after a verify that accepted every draft (its 2 accepted tokens are dropped)
/ rejected, after / during a verify that completes a 4-token indexer block (blk,
blkmid: the dropped cycle crosses a compression-block boundary), the cycle's
first commit, its snapshot copy (refused: then nothing
of the cycle ran, "no GPU work ran", host fields only); plus SIGUSR1 with 300 ms inactive (an
uncontrolled point) and bgfail (buffers fail while inactive).  The engine must
roll the cycle back and the server keep the session at exactly prompt +
completion tokens (the text streamed, finish "background"), the background
save store that many, the background periods commit nothing, the streamed
text be a prefix of the uninterrupted answer, and a "continue" turn (prompt +
the partial answer as the assistant turn + "Continue the story.") answer
byte-identically in the same process (resumed) and in a fresh process on a
copy of the store (log: "kv cache hit ... tokens=N") as the exact reference:
a fresh process without lifecycle that runs the same request stopped by
max_tokens at the same token count ("length"), stores that live session in a
plain background cycle (the kept session's stored entry must equal it byte
for byte, header timestamps aside), then runs the continue turn (the same
decode steps and live session; the points are picked so the
step before the boundary committed 2 tokens, giving the same verify
partition; sig / bgfail land anywhere: when that step rejected, only
same-process == reloaded is required).  A fresh process without kv-disk that
prefills the whole continue prompt is reported (kvoff_*) but not required:
prefill and decode kernels differ in the last bits (fork main's own reload
of the 706-token cold entry in the "off" run differs from it as well).
Known-bad (each must FAIL): DS4_TEST_QWEN_IOS_BG_DECODE_KEEP_BAD=1 (half-done
step kept), =state (recurrent state not restored), DS4_QWEN_IOS_BG_DECODE_KEEP=0
(switch off: session dropped, nothing stored), DS4_TEST_QWEN_IOS_EXPERT_SLOT_LEAK=1
(the expert-slot leak of a refused batch load: the in-process continue fails on
hs2 "expert service failed").  "direct" (no inactive state,
handshakes on) is reported: kept and correct, or dropped cleanly.

Usage: python3 tests/qwen_ios_bg_gate.py --server ./ds4-server --model M.gguf
       [--cases prefill,decode,helper,capshrink,capgrow] [--known-bad] [--bgfail]
       [--chunksave [--chunksave-runs gate:3,gate:9,bgfail:3,bad:3,badstate:3,off:3]]
       [--hsleak [--hsleak-iters 6]]
       [--decodekeep [--dk-runs accmid,rejmid,accv,rejv,first,snap,blk,blkmid,blknostore,sig,bgfail,bad,badstate,off,leak,direct]
        [--ref-server FORK_MAIN_DS4_SERVER]]
Exit 0 = every requested check passed (known-bad: the gate-off run failed as
it must).  A JSON summary is printed last.
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

APP_ENV = {
    "DS4_QWEN4_MTP_DEPTH": "2",
    "DS4_QWEN4_Q4_PAIR2": "1", "DS4_QWEN4_IQ2_MID": "1", "DS4_QWEN4_IQ3XXS_DOWN_TG": "1", "DS4_QWEN4_Q2K_DOWN": "1",
    "DS4_QWEN4_DECODE_BORROW": "1", "DS4_QWEN4_EXPERT_NOCACHE": "1", "DS4_QWEN4_EVENT_HANDSHAKE": "2",
    "DS4_METAL_STREAMING_EXPERT_SLAB_MB": "256",
}
CTX = 16384   # --app-config: 131072 with KV paging (pool 4096), as QwenEngine.m launches the app engine
FILLER = ("The archive keeps a ledger of shipments, each with a origin port, a destination, a cargo class and a "
          "short remark written by the clerk on duty.")


def long_text(n_lines: int, seed: str) -> str:
    return " ".join(f"[{seed}-{i}] {FILLER}" for i in range(n_lines))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, binary, model, log_path, env, extra=()):
        self.port = free_port()
        self.log_path = Path(log_path)
        self.log = open(self.log_path, "w")
        self.cmd = [str(binary), "-m", str(model), "--ssd-streaming", "--ssd-streaming-cache-experts", "3900",
                    "--prefill-chunk", "512", "-c", str(CTX), "-n", "8192", "--host", "127.0.0.1",
                    "--port", str(self.port), "--mtp", "--mtp-draft", "1",
                    "--helper-session", "8192", "--helper-on-demand", *extra]
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     env={**os.environ, **APP_ENV, **env})
        self.url = f"http://127.0.0.1:{self.port}"
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                raise RuntimeError("ds4-server exited:\n" + self.text()[-3000:])
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=2)
                return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("ds4-server not ready")

    def text(self) -> str:
        self.log.flush()
        return self.log_path.read_text(errors="ignore")

    def wait_log(self, pattern, count=1, timeout=300.0, start=0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            ms = list(re.finditer(pattern, self.text()[start:]))
            if len(ms) >= count:
                return ms
            if self.proc.poll() is not None:
                raise AssertionError(f"server exited waiting for {pattern!r}")
            time.sleep(0.05)
        raise AssertionError(f"log never showed {pattern!r} x{count}:\n" + self.text()[-3000:])

    def mark(self) -> int:
        return len(self.text())

    def background(self):
        self.proc.send_signal(signal.SIGUSR1)

    def kill(self):
        self.proc.kill()
        self.proc.wait(timeout=60)
        self.log.close()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


def request(url, messages, max_tokens, slot=None, stream=False, on_token=None):
    """Returns (http_status, text, finish_reason, body_or_error)."""
    body = {"model": "qwen4", "messages": messages, "stream": stream, "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if slot is not None:
        body["ds4_slot"] = slot
    rq = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=3600) as r:
            if not stream:
                j = json.loads(r.read())
                c = j["choices"][0]
                return r.status, c["message"].get("content") or "", c.get("finish_reason"), j
            text, finish, err = [], None, None
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                j = json.loads(line[6:])
                if "error" in j:
                    err = j["error"]
                    continue
                for c in j.get("choices", []):
                    d = c.get("delta", {}).get("content")
                    if d:
                        text.append(d)
                        if on_token:
                            on_token(len(text))
                    if c.get("finish_reason"):
                        finish = c["finish_reason"]
            return r.status, "".join(text), finish, err
    except urllib.error.HTTPError as e:
        return e.code, "", None, e.read().decode(errors="replace")


SYS = {"role": "system", "content": "You are a concise assistant."}
PROMPTS = {
    # ~5K tokens: several 512-token chunks, so a background lands mid-prefill
    "prefill": [SYS, {"role": "user", "content": long_text(150, "P") + "\n\nSummarize the ledger in one sentence."}],
    "decode": [SYS, {"role": "user", "content": "Write a long, detailed story about a lighthouse keeper and a storm."}],
    "helper": [SYS, {"role": "user", "content": long_text(120, "H") + "\n\nWhich ports appear? Answer briefly."}],
    "t1": [SYS, {"role": "user", "content": long_text(40, "A") + "\n\nSummarize in one line."}],
}
N_CMP = {"prefill": 48, "decode": 64, "helper": 48, "t1": 32}


def t2_messages(a1):
    return PROMPTS["t1"] + [{"role": "assistant", "content": a1},
                            {"role": "user", "content": long_text(150, "B") + "\n\nSummarize this second ledger."}]


def period(srv, start):
    """The background period that ended after `start` (state 0)."""
    m = srv.wait_log(r"background submit \(until active\): commits=(\d+) refused=(\d+) exempt=(\d+)", start=start)[0]
    return {"commits": int(m.group(1)), "refused": int(m.group(2)), "exempt": int(m.group(3))}


def bg_during(srv, start_pattern, delay_s, start):
    srv.wait_log(start_pattern, start=start, timeout=600)
    time.sleep(delay_s)
    srv.background()


def run_baseline(args, tmp):
    srv = Server(args.server, args.model, tmp / "baseline.log", {"DS4_LOCK_FILE": str(tmp / "b.lock")})
    try:
        out = {}
        for k in ("prefill", "decode"):
            out[k] = request(srv.url, PROMPTS[k], N_CMP[k])[1]
        out["helper"] = request(srv.url, PROMPTS["helper"], N_CMP["helper"], slot=1)[1]
        out["t1"] = request(srv.url, PROMPTS["t1"], N_CMP["t1"])[1]
        out["t2"] = request(srv.url, t2_messages(out["t1"]), 48)[1]
        return out
    finally:
        srv.stop()


def run_gate(args, tmp, base, gate_on, cases):
    tag = "gate" if gate_on else "gateoff"
    env = {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock"), "DS4_TEST_APP_BG": "sig,300",
           "DS4_QWEN_IOS_DEBUG_BG_SUBMIT": "1", "DS4_TEST_APP_BG_CAPS": "x,x,x,1200,0"}
    if not gate_on:
        env["DS4_QWEN_IOS_BG_GATE"] = "0"
    srv = Server(args.server, args.model, tmp / f"{tag}.log", env)
    res = {}
    try:
        # warm both slots' expert cache a little and create the helper once (cap state like the app)
        request(srv.url, PROMPTS["t1"], 4)
        for case in ("prefill", "decode", "helper", "capshrink", "capgrow"):
            start = srv.mark()
            r = {"case": case}
            if case not in cases:
                # keep the per-cycle DS4_TEST_APP_BG_CAPS index aligned: one background cycle per case
                srv.background()
                srv.wait_log(r"test app active again", start=start)
                period(srv, start)
                continue
            if case in ("prefill", "helper"):
                slot = 1 if case == "helper" else None
                out = {}
                th = threading.Thread(target=lambda: out.setdefault("r", request(srv.url, PROMPTS[case], N_CMP[case], slot=slot)))
                th.start()
                bg_during(srv, r"prompt start", 1.2, start)
                th.join()
                st, text, finish, body = out["r"]
                r["status"] = st
                r["stopped_bg"] = st == 503 and "app in background" in str(body)
                srv.wait_log(r"test app active again", start=start)
                r.update(period(srv, start))
                log = srv.text()[start:]
                r["prefill_stopped_log"] = "prefill stopped: app in background" in log
                if case == "helper":
                    r["helper_ended_app"] = "helper on demand: ending (the app left the foreground)" in log
                    r["sync_failed"] = "Metal synchronize failed" in log
                    r["cap_failed"] = bool(re.search(r"cache cap \d+ failed", log))
                    r["cap_deferred"] = "deferred: app in background" in log
                again = request(srv.url, PROMPTS[case], N_CMP[case], slot=slot)
                r["again_equal"] = again[0] == 200 and again[1] == base[case]
                r["ok"] = (r["stopped_bg"] and r["prefill_stopped_log"] and r["commits"] + r["exempt"] == 0 and r["refused"] >= 1
                           and r["again_equal"])
                if case == "helper":
                    r["ok"] = (r["ok"] and r["helper_ended_app"] and not r["sync_failed"] and not r["cap_failed"]
                               and r["cap_deferred"])
            elif case == "decode":
                fired = threading.Event()

                def on_tok(n):
                    if n == 12 and not fired.is_set():
                        fired.set()
                        srv.background()
                st, text, finish, err = request(srv.url, PROMPTS["decode"], 1500, stream=True, on_token=on_tok)
                r["status"], r["finish"], r["tokens_text_len"] = st, finish, len(text)
                srv.wait_log(r"test app active again", start=start)
                r.update(period(srv, start))
                again = request(srv.url, PROMPTS["decode"], N_CMP["decode"])
                r["again_equal"] = again[0] == 200 and again[1] == base["decode"]
                r["ok"] = fired.is_set() and finish == "background" and r["commits"] + r["exempt"] == 0 and r["again_equal"]
            elif case in ("capshrink", "capgrow"):
                srv.background()
                srv.wait_log(r"test app active again", start=start)
                r.update(period(srv, start))
                log = srv.text()[start:]
                m = re.search(r"test app background cap (\d+): apply rc=(-?\d+) applied=(\d+)", log)
                r["bg_apply"] = m.group(0) if m else None
                if case == "capshrink":
                    r["ok"] = bool(m) and m.group(2) == "1" and int(m.group(3)) <= 1200 and r["commits"] + r["exempt"] == 0
                else:
                    r["deferred"] = "deferred: app in background" in log
                    # applied by the idle path once active
                    try:
                        srv.wait_log(r"cache cap lifted \(idle\)", start=start, timeout=30)
                        r["applied_active"] = True
                    except AssertionError:
                        r["applied_active"] = False
                    r["ok"] = r["deferred"] and r["applied_active"] and r["commits"] + r["exempt"] == 0
            res[case] = r
            print(json.dumps({tag: r}), flush=True)
        return res
    finally:
        srv.stop()


def run_hsrace(args, tmp, base):
    """A handshake batch refused after its job was queued (the app entered the
    background while that layer was encoded): DS4_TEST_QWEN_IOS_HS_REFUSE=<n>
    refuses the n-th handshake flush.  The waiter must fail at once (no 60 s
    timeout, no hang), the request fail, the session be dropped, and the next
    request == baseline."""
    env = {"DS4_LOCK_FILE": str(tmp / "hs.lock"), "DS4_TEST_QWEN_IOS_HS_REFUSE": "30",
           "DS4_TEST_APP_BG": "sig,300", "DS4_QWEN_IOS_DEBUG_BG_SUBMIT": "1"}
    srv = Server(args.server, args.model, tmp / "hsrace.log", env)
    r = {"case": "hsrace"}
    try:
        t0 = time.time()
        st, text, finish, body = request(srv.url, PROMPTS["decode"], N_CMP["decode"])
        r["first_s"] = round(time.time() - t0, 1)
        r["first_status"], r["first_finish"] = st, finish
        log = srv.text()
        r["refused_log"] = "not committed (app in background)" in log and "DS4_TEST_QWEN_IOS_HS_REFUSE" in log
        r["never_committed_log"] = "never committed (app in background)" in log
        r["timeout_log"] = "timeout waiting for the GPU router" in log
        # the app comes back (state 1 -> 2 -> 0): clears the background handshake failure
        start = srv.mark()
        srv.background()
        srv.wait_log(r"test app active again", start=start)
        r.update(period(srv, start))
        r["hs_cleared"] = "cleared the failure from the background stop" in srv.text()
        again = request(srv.url, PROMPTS["decode"], N_CMP["decode"])
        r["again_equal"] = again[0] == 200 and again[1] == base["decode"]
        r["first_differs_or_failed"] = st != 200 or finish == "error" or text != base["decode"]
        r["ok"] = (r["refused_log"] and r["never_committed_log"] and not r["timeout_log"] and r["first_s"] < 50
                   and r["first_finish"] == "background" and r["again_equal"])
    finally:
        srv.stop()
    print(json.dumps({"hsrace": r}), flush=True)
    return r


def run_bgfail_active(args, tmp):
    """Known-bad for the lifecycle classification: the same failing buffers
    (DS4_TEST_QWEN_IOS_BG_FAIL=1) while the app stays ACTIVE
    (DS4_TEST_APP_BG_STAY_ACTIVE=1, state 0 throughout) are a foreground fault:
    the prefill must still be answered 500 "prefill failed", not 503."""
    env = {"DS4_LOCK_FILE": str(tmp / "fa.lock"), "DS4_TEST_APP_BG": "sig,300", "DS4_TEST_QWEN_IOS_BG_FAIL": "1",
           "DS4_TEST_APP_BG_INACTIVE_MS": "600", "DS4_TEST_APP_BG_STAY_ACTIVE": "1"}
    srv = Server(args.server, args.model, tmp / "bgfail-active.log", env)
    r = {"case": "bgfail-active"}
    try:
        start = srv.mark()
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("r", request(srv.url, PROMPTS["prefill"], 16)))
        th.start()
        bg_during(srv, r"prompt start", 1.0, start)
        th.join()
        srv.wait_log(r"test app active again", start=start)
        log = srv.text()[start:]
        r["status"] = out["r"][0]
        r["body"] = str(out["r"][3])[:120]
        r["failed_buffers"] = "test: app suspended" in log
        r["prefill_failed_body"] = "prefill failed" in r["body"]
        r["prefill_stopped_log"] = "prefill stopped: app in background" in log
        r["ok"] = (r["failed_buffers"] and r["status"] == 500 and r["prefill_failed_body"]
                   and not r["prefill_stopped_log"])
    finally:
        srv.stop()
    print(json.dumps({"bgfail_active": r}), flush=True)
    return r


def kv_files(d: Path):
    return sorted(p for p in d.glob("*.kv"))


def same_entry(a: Path, b: Path) -> bool:
    """Two KV store files with the same payload: equal except the header's
    created / last-used timestamps (bytes 24..39)."""
    da, db = a.read_bytes(), b.read_bytes()
    return len(da) == len(db) and da[:24] == db[:24] and da[40:] == db[40:]


def bgfail_live_reference(args, tmp, base):
    """The store the background chunk save is expected to leave: turn 1 in a
    fresh process, then a plain background cycle (no turn 2) that persists
    turn 1's live session.  Returns (store dir, turn-2 answer of a fresh
    process on it)."""
    kv = tmp / "kv-live-ref"
    kv.mkdir()
    extra = ("--kv-disk-dir", str(kv), "--kv-disk-space-mb", "4096")
    srv = Server(args.server, args.model, tmp / "bgfail-liveref.log",
                 {"DS4_LOCK_FILE": str(tmp / "f4.lock"), "DS4_TEST_APP_BG": "sig,300"}, extra)
    try:
        a1 = request(srv.url, PROMPTS["t1"], N_CMP["t1"])[1]
        assert a1 == base["t1"]
        srv.wait_log(r"kv cache stored tokens=\d+ trimmed=\d+ reason=cold")
        start = srv.mark()
        srv.background()
        srv.wait_log(r"test app active again", start=start)
    finally:
        srv.kill()
    run = tmp / "kv-live-ref-run"
    shutil.copytree(kv, run)
    srv = Server(args.server, args.model, tmp / "bgfail-liveref-t2.log", {"DS4_LOCK_FILE": str(tmp / "f5.lock")},
                 ("--kv-disk-dir", str(run), "--kv-disk-space-mb", "4096"))
    try:
        return kv, request(srv.url, t2_messages(a1), 48)[1]
    finally:
        srv.stop()


def run_bgfail(args, tmp, base):
    kv, snap = tmp / "kv", tmp / "kv-before-t2"
    kv.mkdir(exist_ok=True)
    env = {"DS4_LOCK_FILE": str(tmp / "f.lock"), "DS4_TEST_APP_BG": "sig,300", "DS4_TEST_QWEN_IOS_BG_FAIL": "1",
           "DS4_TEST_APP_BG_INACTIVE_MS": "600", "DS4_QWEN_IOS_DEBUG_BG_SUBMIT": "1"}
    extra = ("--kv-disk-dir", str(kv), "--kv-disk-space-mb", "4096")
    r = {}
    srv = Server(args.server, args.model, tmp / "bgfail.log", env, extra)
    try:
        st, a1, _, _ = request(srv.url, PROMPTS["t1"], N_CMP["t1"])
        r["t1_equal"] = a1 == base["t1"]
        srv.wait_log(r"kv cache stored tokens=\d+ trimmed=\d+ reason=cold")
        shutil.copytree(kv, snap)   # the store before turn 2
        start = srv.mark()
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("r", request(srv.url, t2_messages(a1), 48)))
        th.start()
        bg_during(srv, r"prompt start", 1.0, start)
        th.join()
        r["t2_status"] = out["r"][0]
        r["t2_body"] = str(out["r"][3])[:120]
        srv.wait_log(r"test app active again", start=start)
        log = srv.text()[start:]
        r["t2_prefill_stopped_log"] = "prefill stopped: app in background" in log
        r["refused_by_ios_sim"] = "test: app suspended" in log
        m = re.search(r"app background kv save: (\S+) tokens=(\d+)", log)
        r["bg_save"] = m.group(0) if m else None
        r.update(period(srv, start))
    finally:
        srv.kill()   # iOS terminates the suspended app
    after = tmp / "kv-after-bgfail"
    shutil.copytree(kv, after)   # pristine copy (the runs below add their own saves)
    files = kv_files(kv)
    r["kv_files"] = len(files)
    r["kv_new_or_changed"] = sorted(p.name for p in files
                                    if not (snap / p.name).exists() or (snap / p.name).read_bytes() != p.read_bytes())
    # reference: a fresh process on the store from before turn 2 (same restore path, no refused work)
    ref_dir = tmp / "kv-ref"
    shutil.copytree(snap, ref_dir)
    srv = Server(args.server, args.model, tmp / "bgfail-ref.log", {"DS4_LOCK_FILE": str(tmp / "f1.lock")},
                 ("--kv-disk-dir", str(ref_dir), "--kv-disk-space-mb", "4096"))
    try:
        ref_t2 = request(srv.url, t2_messages(a1), 48)[1]
    finally:
        srv.stop()
    r["ref_t2"] = ref_t2[:60]
    # background chunk save: turn 2 failed in its first chunk, so the session kept is turn 1's live
    # state (its checkpoint, the boundary of that chunk) and the background save stores it.  Its
    # reference is then fork-main's own background save of that same live session (no turn 2):
    # the entry must be the same payload and a fresh process on either answers turn 2 the same.
    # Without a new entry (DS4_QWEN_IOS_BG_CHUNK_SAVE=0) the reference is the store before turn 2.
    live_ref = None
    if r["kv_new_or_changed"]:
        live_dir, live_t2 = bgfail_live_reference(args, tmp, base)
        r["live_ref_t2"] = live_t2[:60]
        r["kept_entry_same"] = all((live_dir / n).exists() and same_entry(after / n, live_dir / n)
                                   for n in r["kv_new_or_changed"])
        live_ref = live_t2
    # fresh process on the store the refused turn left: turn 2 == reference
    srv = Server(args.server, args.model, tmp / "bgfail-reload.log", {"DS4_LOCK_FILE": str(tmp / "f2.lock")}, extra)
    try:
        st, a2, _, _ = request(srv.url, t2_messages(a1), 48)
        r["reload_equal"] = st == 200 and a2 == (ref_t2 if live_ref is None else live_ref)
        m = re.findall(r"kv cache (?:hit|restored|loaded)[^\n]*", srv.text())
        r["reload_log"] = m[:3]
    finally:
        srv.stop()
    # corrupt the entry the reload used (4 KiB in the middle of its payload), on a copy of the
    # post-refusal store -> the next fresh process must reject it or answer differently
    hit = re.search(r"file=(\S+\.kv)", " ".join(r["reload_log"]))
    corrupt_dir = tmp / "kv-corrupt"
    shutil.copytree(after, corrupt_dir)
    extra_c = ("--kv-disk-dir", str(corrupt_dir), "--kv-disk-space-mb", "4096")
    if hit:
        f = corrupt_dir / Path(hit.group(1)).name
        r["corrupted_file"] = f.name
        size = f.stat().st_size
        with open(f, "r+b") as fh:
            fh.seek(size // 2)
            fh.write(b"\x7f" * 4096)
        srv = Server(args.server, args.model, tmp / "bgfail-corrupt.log", {"DS4_LOCK_FILE": str(tmp / "f3.lock")}, extra_c)
        try:
            st, a2c, _, _ = request(srv.url, t2_messages(a1), 48)
            log = srv.text()
            r["corrupt_rejected"] = bool(re.search(r"kv cache[^\n]*(reject|invalid|corrupt|failed|mismatch)", log))
            r["corrupt_differs"] = a2c != (ref_t2 if live_ref is None else live_ref)
            r["corrupt_caught"] = r["corrupt_rejected"] or r["corrupt_differs"]
        finally:
            srv.stop()
    else:
        r["corrupt_caught"] = None   # the reload used no entry: nothing to corrupt (reported)
    # refused while only inactive (iOS before didEnterBackground): answered as a background stop
    r["ok"] = bool(r["t1_equal"] and r["refused_by_ios_sim"] and r["reload_equal"] and r["commits"] + r["exempt"] == 0
                   and r.get("kept_entry_same", True)
                   and r["t2_status"] == 503 and "app in background" in r["t2_body"] and r["t2_prefill_stopped_log"])
    print(json.dumps({"bgfail": r}), flush=True)
    return r


CS_N = 48
CS_PROMPT = PROMPTS["prefill"]   # ~5.6K tokens; --cs-lines N makes it N filler lines (~37 tokens each)


def cs_prompt():
    return CS_PROMPT


def cs_baseline(args, tmp, msgs, tag="cs-baseline"):
    srv = Server(args.server, args.model, tmp / f"{tag}.log", {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock")})
    try:
        st, text, _, _ = request(srv.url, msgs, CS_N)
        assert st == 200, st
        return text
    finally:
        srv.stop()


def tail_prompt(args, tmp):
    """A prompt whose length is k*512 + 2, so its last prefill chunk is 2 tokens and runs the
    expert handshakes (hs2 only serves batches of <= 3 rows).  Probed on one server
    (usage.prompt_tokens), padded with " ok" words."""
    srv = Server(args.server, args.model, tmp / "tail-probe.log", {"DS4_LOCK_FILE": str(tmp / "tp.lock")})
    try:
        pad = 0
        for _ in range(6):
            msgs = [SYS, {"role": "user", "content": long_text(40, "T") + " ok" * pad + "\n\nSummarize in one line."}]
            st, _, _, j = request(srv.url, msgs, 1)
            n = j["usage"]["prompt_tokens"]
            if n % 512 == 2:
                return msgs, n
            pad += (2 - n % 512) % 512 if n % 512 <= 2 else 514 - n % 512
        raise AssertionError("could not build a k*512+2 prompt")
    finally:
        srv.stop()


def run_chunksave(args, tmp, base_text, mode, k, msgs=None):
    """One background-chunk-save scenario.  mode: gate | bgfail | bad | badstate | off |
    hstail (the app enters the background at the first handshake flush, in a final chunk of
    2 tokens: DS4_TEST_QWEN_IOS_HS_REFUSE=1; k = the full chunks before it).  A refused
    handshake flush leaves a job queued, so the engine cannot show the GPU idle and the tail
    chunk always drops the session (old handling): hstail checks that drop is clean (503, no
    hang, nothing stored, answers == baseline).  The "kept" branch below is only tolerated."""
    msgs = msgs or cs_prompt()
    tag = f"cs-{mode}-{k}"
    kv = tmp / f"{tag}-kv"
    kv.mkdir()
    env = {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock"), "DS4_TEST_APP_BG": "sig,300",
           "DS4_QWEN_IOS_DEBUG_BG_SUBMIT": "1"}
    if mode == "bgfail":
        env.update({"DS4_TEST_QWEN_IOS_BG_FAIL": "1", "DS4_TEST_APP_BG_INACTIVE_MS": "600"})
    elif mode == "bad":
        env["DS4_TEST_QWEN_IOS_BG_CHUNK_SAVE_BAD"] = "1"
    elif mode == "badstate":
        env["DS4_TEST_QWEN_IOS_BG_CHUNK_SAVE_BAD"] = "state"
    elif mode == "off":
        env["DS4_QWEN_IOS_BG_CHUNK_SAVE"] = "0"
    elif mode == "hstail":
        env["DS4_TEST_QWEN_IOS_HS_REFUSE"] = "1"
    extra = ("--kv-disk-dir", str(kv), "--kv-disk-space-mb", "16384")
    want = k * 512
    r = {"case": tag, "want_tokens": want, "ctx": CTX}
    srv = Server(args.server, args.model, tmp / f"{tag}.log", env, extra)
    try:
        start = srv.mark()
        out = {}
        t0 = time.time()
        th = threading.Thread(target=lambda: out.setdefault("r", request(srv.url, msgs, CS_N)))
        th.start()
        chunk_s = 0.0
        if mode == "hstail":
            th.join()   # the hook put the app in the background at the tail chunk's first flush
            r["answer_s"] = round(time.time() - t0, 1)
            srv.background()   # the app's lifecycle around it: persist, then active again
        else:
            # chunk k done (progress "prefill chunk <k*512>/"): wait ~1/3 of a chunk, then background
            ms = srv.wait_log(rf"prefill chunk {want}/\d+", start=start, timeout=3600)
            t_done = time.time()
            m = re.search(r"chunk=([\d.]+) t/s", ms[0].group(0) + srv.text()[start + ms[0].end():][:200])
            chunk_s = 512.0 / float(m.group(1)) if m and float(m.group(1)) > 0 else 6.0
            time.sleep(max(0.3, chunk_s / 3.0 - (time.time() - t_done)))
            srv.background()
            th.join()
        st, _, _, body = out["r"]
        r["status"], r["body"] = st, str(body)[:80]
        srv.wait_log(r"test app active again", start=start)
        log = srv.text()[start:]
        r.update(period(srv, start))
        r["chunk_s"] = round(chunk_s, 2)
        mi = re.search(r"prefill chunk at (\d+) \((\d+) tokens\) interrupted by the app lifecycle; "
                       r"session kept at the last completed chunk \((\d+) tokens\)", log)
        r["engine_rollback"] = [int(mi.group(1)), int(mi.group(3))] if mi else None
        mp = re.search(r"KV paging at the rollback: block writes so far (\d+), offline blocks (\d+); "
                       r"blocks at/after the boundary: (\d+) resident, (\d+) stored", log)
        r["paging_at_rollback"] = [int(x) for x in mp.groups()] if mp else None
        r["paging_on"] = "KV paging on:" in srv.text()
        mk = re.search(r"session kept at (\d+) tokens \(last completed prefill chunk\)", log)
        r["server_kept"] = int(mk.group(1)) if mk else None
        r["dropped"] = "session dropped" in log
        r["quiesce_refused"] = "GPU not idle, session not kept" in log
        r["hs_refused"] = "DS4_TEST_QWEN_IOS_HS_REFUSE" in log
        ms_ = re.search(r"app background kv save: (\S+) tokens=(\d+)", log)
        r["bg_save"] = [ms_.group(1), int(ms_.group(2))] if ms_ else None
        progress = [int(x) for x in re.findall(r"prefill chunk (\d+)/\d+", log)]
        totals = [int(x) for x in re.findall(r"prefill chunk \d+/(\d+)", log)]
        r["last_progress"] = max(progress) if progress else 0
        r["prompt_tokens"] = max(totals) if totals else 0
        shutil.copytree(kv, tmp / f"{tag}-kv-after")   # the store as the background save left it
        # the same prompt in the same process: resumes from the kept boundary
        st2, text2, _, _ = request(srv.url, msgs, CS_N)
        r["inproc_equal"] = st2 == 200 and text2 == base_text
    finally:
        srv.kill()   # iOS terminates the suspended app
    # fresh process on the store the background save left
    kv2 = tmp / f"{tag}-kv-after"
    srv = Server(args.server, args.model, tmp / f"{tag}-reload.log",
                 {"DS4_LOCK_FILE": str(tmp / f"{tag}-r.lock"), "DS4_QWEN4_KV_PAGE_STATS": "1"},
                 ("--kv-disk-dir", str(kv2), "--kv-disk-space-mb", "16384"))
    try:
        st3, text3, _, _ = request(srv.url, msgs, CS_N)
        mh = re.search(r"kv cache hit text[^\n]* tokens=(\d+)", srv.text())
        r["reload_hit_tokens"] = int(mh.group(1)) if mh else None
        r["reload_equal"] = st3 == 200 and text3 == base_text
        r["reload_text"] = text3[:60]
    finally:
        srv.stop()
    common = (r["status"] == 503 and "app in background" in r["body"] and r["commits"] + r["exempt"] == 0
              and r["inproc_equal"] and r["reload_equal"])
    if mode == "hstail":
        # no hang; the tail chunk's work was refused (the hook); either the old drop (nothing new
        # stored) or a rollback to exactly k*512 that is stored and reloads at k*512
        kept_ok = (r["engine_rollback"] == [want, want] and r["server_kept"] == want and not r["dropped"]
                   and r["bg_save"] == ["stored", want] and r["reload_hit_tokens"] == want)
        drop_ok = (r["engine_rollback"] is None and r["server_kept"] is None
                   and (r["bg_save"] is None or r["bg_save"][0] != "stored")
                   and r["reload_hit_tokens"] in (None,) + tuple(range(0, want + 1, 2048)))
        r["outcome"] = "kept" if kept_ok else "dropped" if drop_ok else "bad"
        r["ok"] = bool(common and r["hs_refused"] and r["answer_s"] < 120 and r["prompt_tokens"] == want + 2
                       and (kept_ok or drop_ok))
    else:
        r["ok"] = bool(
            common and (r["refused"] >= 1 if mode != "bgfail" else True)
            and r["last_progress"] == want
            and r["engine_rollback"] == [want, want] and r["server_kept"] == want and not r["dropped"]
            and r["bg_save"] == ["stored", want]
            and r["reload_hit_tokens"] == want
            # paged runs: blocks had been written to the page file before the rollback
            and (not r["paging_on"] or (r["paging_at_rollback"] is not None and r["paging_at_rollback"][0] > 0)))
    print(json.dumps({"chunksave": r}), flush=True)
    return r


HSLEAK_CAPS = [2979, 1069, 3282, 1325, 2405, 1069, 2676, 1325]
AUDIT_RE = r"cache audit (\w+): slots (\d+) entries (\d+) free (\d+) unused (\d+) lost (-?\d+) standalone (\d+)"


def run_hsleak(args, tmp, tag, iters, extra_env):
    """bg-refused decode -> cap shrink (idle) -> fresh turn, `iters` times in one server."""
    caps = [0]   # after the warm job
    for i in range(iters):
        caps += [HSLEAK_CAPS[i % len(HSLEAK_CAPS)], 0]   # after the bg job: shrink; after the fresh turn: lift
    env = {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock"), "DS4_TEST_APP_BG": "sig,300", "DS4_TEST_APP_BG_INACTIVE_MS": "300",
           "DS4_QWEN4_DECODE_BORROW": "0", "DS4_QWEN_IOS_CACHE_AUDIT": "1",
           "DS4_QWEN_IOS_TEST_IDLE_CAPS": ",".join(map(str, caps)), **extra_env}
    srv = Server(args.server, args.model, tmp / f"{tag}.log", env)
    r = {"case": tag, "iters": [], "turn_errors": 0, "bg_stops": 0}
    try:
        request(srv.url, PROMPTS["t1"], 4)
        for i in range(iters):
            start = srv.mark()
            k = 3 + (i * 7) % 15
            fired = threading.Event()

            def on_tok(n, k=k, fired=fired):
                if n == k and not fired.is_set():
                    fired.set()
                    srv.background()
            st, text, finish, err = request(srv.url, PROMPTS["decode"], 400, stream=True, on_token=on_tok)
            srv.wait_log(r"test app active again", start=start, timeout=120)
            msgs = [SYS, {"role": "user", "content": long_text(2 + (i * 5) % 18, f"L{i}") + "\n\nSummarize briefly."}]
            st2, t2, fin2, b2 = request(srv.url, msgs, 24)
            it = {"i": i, "bg_finish": finish, "turn": [st2, fin2]}
            r["bg_stops"] += finish == "background"
            if st2 != 200 or fin2 not in ("stop", "length"):
                r["turn_errors"] += 1
            r["iters"].append(it)
            print(json.dumps({tag: it}), flush=True)
        log = srv.text()
    finally:
        srv.stop()
    audits = re.findall(AUDIT_RE, log)
    r["audits"] = len(audits)
    r["max_lost"] = max((int(a[5]) for a in audits), default=None)
    r["max_standalone"] = max((int(a[6]) for a in audits), default=None)
    r["service_failed"] = len(re.findall(r"handshake2: layer \d+ expert service failed \((?!wait)", log))
    r["refused"] = "not committed (app in background)" in log
    r["clean"] = (r["turn_errors"] == 0 and r["audits"] >= iters and r["max_lost"] == 0 and r["max_standalone"] == 0
                  and r["service_failed"] == 0)
    return r


def run_loadfail(args, tmp, tag, extra_env, fail_at="5,60,200,400"):
    """Deterministic: DS4_TEST_QWEN_IOS_LOAD_FAIL_AT fails decode-sized batch loads
    (the hs2 service's) after their slots were reserved, as the refused flush does
    in the background.  Each failing request may fail; the others must answer, and no
    cache audit may show lost slots or standalone entries."""
    env = {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock"), "DS4_QWEN4_DECODE_BORROW": "0", "DS4_QWEN_IOS_CACHE_AUDIT": "1",
           "DS4_TEST_QWEN_IOS_LOAD_FAIL_AT": fail_at, "DS4_QWEN_IOS_TEST_IDLE_CAPS": "0,2405,0,1325,0,2979,0", **extra_env}
    srv = Server(args.server, args.model, tmp / f"{tag}.log", env)
    r = {"case": tag, "turns": []}
    try:
        for i in range(8):
            start = srv.mark()
            msgs = [SYS, {"role": "user", "content": long_text(3 + (i * 11) % 40, f"F{i}") + "\n\nWrite a short story about it."}]
            st, text, fin, body = request(srv.url, msgs, 48)
            failed_here = "DS4_TEST_QWEN_IOS_LOAD_FAIL_AT" in srv.text()[start:]
            r["turns"].append([st, fin, failed_here])
            print(json.dumps({tag: r["turns"][-1]}), flush=True)
        log = srv.text()
    finally:
        srv.stop()
    audits = re.findall(AUDIT_RE, log)
    r["forced"] = log.count("DS4_TEST_QWEN_IOS_LOAD_FAIL_AT")
    r["max_lost"] = max((int(a[5]) for a in audits), default=None)
    r["max_standalone"] = max((int(a[6]) for a in audits), default=None)
    r["service_failed"] = len(re.findall(r"handshake2: layer \d+ expert service failed \((?!wait)", log))
    r["bad_turns"] = sum(1 for st, fin, f in r["turns"] if not f and (st != 200 or fin not in ("stop", "length")))
    r["clean"] = r["forced"] >= 2 and r["max_lost"] == 0 and r["max_standalone"] == 0 and r["bad_turns"] == 0
    return r


def run_hsrecover(args, tmp, tag, extra_env):
    """One foreground handshake-2 failure (DS4_TEST_QWEN4_HS2_FAIL_AT): that request
    fails; the next requests and a cache cap must work again."""
    env = {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock"), "DS4_TEST_QWEN4_HS2_FAIL_AT": "60",
           "DS4_QWEN_IOS_TEST_IDLE_CAPS": "0,2405,0", **extra_env}
    srv = Server(args.server, args.model, tmp / f"{tag}.log", env)
    r = {"case": tag}
    try:
        first = request(srv.url, PROMPTS["decode"], 64)
        again = [request(srv.url, PROMPTS["t1"], 24), request(srv.url, PROMPTS["decode"], 24)]
        log = srv.text()
    finally:
        srv.stop()
    r["forced"] = "DS4_TEST_QWEN4_HS2_FAIL_AT" in log
    r["first"] = [first[0], first[2]]
    r["again"] = [[a[0], a[2]] for a in again]
    r["cleared"] = "cleared the foreground failure" in log
    r["cap_applied"] = bool(re.search(r"cache cap set(?: \(idle\))?: slots \d+ -> \d+ \(cap 2405\)", log))
    r["cap_failed"] = bool(re.search(r"cache cap \d+ failed", log))
    r["recovered"] = (r["forced"] and (first[0] != 200 or first[2] == "error")
                      and all(a[0] == 200 and a[2] in ("stop", "length") for a in again)
                      and r["cap_applied"] and not r["cap_failed"])
DK_MAX = 600   # decode budget of the interrupted request (the background lands well before)
DK_CONT = 48
DK_LINES = 18   # --dk-lines: prompt filler lines (~37 tokens each; 540 = ~20K tokens, past the app's KV pool)
DK_RUNS = "accmid,rejmid,accv,rejv,first,snap,blk,blkmid,blknostore,sig,bgfail,bad,badstate,off,leak,direct"


def dk_prompt():
    return [SYS, {"role": "user", "content": long_text(DK_LINES, "D") +
                  "\n\nNow write a long, detailed story about a lighthouse keeper and a storm."}]


def dk_continue(text):
    return dk_prompt() + [{"role": "assistant", "content": text},
                          {"role": "user", "content": "Continue the story."}]


def dk_reference(args, tmp):
    """Uninterrupted run (no lifecycle): the full greedy answer, prompt tokens, and each
    decode cycle's outcome ('accept' / 'reject' / 'plain', in order) with its commit count."""
    env = {"DS4_LOCK_FILE": str(tmp / "dk-ref.lock"), "DS4_QWEN4_SPEC_TRACE": "1",
           "DS4_QWEN_IOS_BG_DECODE_KEEP_TRACE": "1"}
    srv = Server(args.ref_server or args.server, args.model, tmp / "dk-ref.log", env)
    try:
        st, text, finish, j = request(srv.url, dk_prompt(), DK_MAX)
        assert st == 200, st
        log = srv.text()
    finally:
        srv.stop()
    spec = list(re.finditer(r"ds4: spec pos (\d+) token -?\d+ (?:draft -?\d+ (accept|reject)|plain)", log))
    outcomes = [m.group(2) or "plain" for m in spec]
    positions = [int(m.group(1)) for m in spec]
    commits = [int(x) for x in re.findall(r"decode cycle commits=(\d+)", log)]
    snaps = [float(x) for x in re.findall(r"decode snapshot pos=\d+ copied ([\d.]+) ms", log)]
    return {"text": text, "prompt_tokens": j["usage"]["prompt_tokens"], "outcomes": outcomes, "positions": positions,
            "commits": commits, "snap_ms": snaps}


def dk_cont_reference(args, tmp, text, cache):
    """A fresh process without kv-disk answers the continue turn."""
    if text in cache:
        return cache[text]
    tag = f"dk-contref-{len(cache)}"
    srv = Server(args.ref_server or args.server, args.model, tmp / f"{tag}.log",
                 {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock"), "DS4_TEST_DUMP_PROMPT_IDS": str(tmp / f"{tag}.ids")})
    try:
        st, out, _, j = request(srv.url, dk_continue(text), DK_CONT)
        assert st == 200, st
        ids = json.loads((tmp / f"{tag}.ids").read_text().splitlines()[-1])["ids"]
        cache[text] = (out, ids)
        return cache[text]
    finally:
        srv.stop()


def dk_exact_reference(args, tmp, tag, completion, text):
    """The same request in a fresh process without lifecycle, stopped by max_tokens at exactly
    `completion` tokens ("length"): the same decode steps (the same verify partition when the
    step before the boundary committed 2 tokens or ran plain) and the same live session.  A
    plain background cycle then stores that live session (the payload the kept session's
    save must equal byte for byte), and the continue turn runs in that process."""
    kv = tmp / f"{tag}-exact-kv"
    kv.mkdir()
    srv = Server(args.ref_server or args.server, args.model, tmp / f"{tag}-exact.log",
                 {"DS4_LOCK_FILE": str(tmp / f"{tag}-x.lock"), "DS4_TEST_APP_BG": "sig,300"},
                 ("--kv-disk-dir", str(kv), "--kv-disk-space-mb", "16384"))
    try:
        st, t1, fin, _ = request(srv.url, dk_prompt(), completion)
        start = srv.mark()
        srv.background()
        srv.wait_log(r"test app active again", start=start)
        m = re.search(r"app background kv save: (\S+) tokens=(\d+)", srv.text()[start:])
        shutil.copytree(kv, tmp / f"{tag}-exact-kv-after")
        st2, t2, _, _ = request(srv.url, dk_continue(text), DK_CONT)
        return {"first_same": st == 200 and t1 == text and fin == "length", "cont": t2 if st2 == 200 else None,
                "save": [m.group(1), int(m.group(2))] if m else None, "kv": tmp / f"{tag}-exact-kv-after"}
    finally:
        srv.stop()


def dk_points(ref):
    """Hook specs for the runs, from the uninterrupted run's cycle outcomes."""
    oc = ref["outcomes"]
    # cycle n (1-based) with the given outcome whose previous cycle accepted (2 tokens): the
    # boundary then follows a 2-token step, so the exact reference has the same partition

    def pick(outcome, after):
        return next(i + 1 for i in range(after, len(oc)) if oc[i] == outcome and oc[i - 1] == "accept")
    acc, rej = pick("accept", 14), pick("reject", 14)
    acc2, rej2, acc3 = pick("accept", acc + 4), pick("reject", rej + 4), pick("accept", 40)
    # a cycle whose 2-row verify completes a 4-token indexer block (rows p, p+1 with
    # (p + 2) // 4 > p // 4): the dropped cycle crossed a compression-block boundary
    pos = ref["positions"]
    blk = next(i + 1 for i in range(30, len(oc)) if oc[i] == "accept" and oc[i - 1] == "accept"
               and (pos[i] + 2) // 4 > pos[i] // 4)
    return {"accmid": f"{acc}:2", "rejmid": f"{rej}:2", "accv": f"{acc2}:v", "rejv": f"{rej2}:v",
            # badstate after a whole verify: every layer's recurrent state then moved (an early
            # refusal can land before the first GDN layer ran, where restoring changes nothing)
            "first": f"{acc3}:1", "bad": f"{acc}:2", "badstate": f"{acc2}:v", "off": f"{acc}:2",
            "direct": f"{acc}:3:direct", "leak": f"{acc}:2", "snap": f"{acc2}:0",
            "blk": f"{blk}:v", "blkmid": f"{blk}:3",
            # known-bad: the reload sees an empty store (no entry): the hit check must fail
            "blknostore": f"{blk}:v"}


def run_decodekeep(args, tmp, ref, mode, point, cont_cache, idx=0):
    tag = f"dk-{mode}" + (f"-{idx}" if idx else "")
    kv = tmp / f"{tag}-kv"
    kv.mkdir()
    env = {"DS4_LOCK_FILE": str(tmp / f"{tag}.lock"), "DS4_TEST_APP_BG": "sig,300",
           "DS4_QWEN_IOS_DEBUG_BG_SUBMIT": "1", "DS4_QWEN4_SPEC_TRACE": "1",
           "DS4_TEST_DUMP_PROMPT_IDS": str(tmp / f"{tag}.ids")}
    hook = mode not in ("sig", "sigoff", "bgfail")
    if hook:
        env["DS4_TEST_QWEN_IOS_BG_DECODE"] = point
    if mode in ("sig", "sigoff"):
        env["DS4_TEST_APP_BG_INACTIVE_MS"] = "300"
        if mode == "sigoff":
            env["DS4_QWEN_IOS_BG_DECODE_KEEP"] = "0"
    elif mode == "bgfail":
        env.update({"DS4_TEST_QWEN_IOS_BG_FAIL": "1", "DS4_TEST_APP_BG_INACTIVE_MS": "600"})
    elif mode == "bad":
        env["DS4_TEST_QWEN_IOS_BG_DECODE_KEEP_BAD"] = "1"
    elif mode == "badstate":
        env["DS4_TEST_QWEN_IOS_BG_DECODE_KEEP_BAD"] = "state"
    elif mode == "off":
        env["DS4_QWEN_IOS_BG_DECODE_KEEP"] = "0"
    elif mode == "leak":
        env["DS4_TEST_QWEN_IOS_EXPERT_SLOT_LEAK"] = "1"
    extra = ("--kv-disk-dir", str(kv), "--kv-disk-space-mb", "16384")
    r = {"case": tag, "point": point if hook else None, "ctx": CTX}
    srv = Server(args.server, args.model, tmp / f"{tag}.log", env, extra)
    try:
        start = srv.mark()
        fired = threading.Event()

        def on_tok(n):
            if not hook and n == 40 and not fired.is_set():
                fired.set()
                srv.background()
        st, text, finish, err = request(srv.url, dk_prompt(), DK_MAX, stream=True, on_token=on_tok)
        r["status"], r["finish"], r["text_len"] = st, finish, len(text)
        if hook:
            srv.background()   # the app's lifecycle after the hook's background: persist, then active
        srv.wait_log(r"test app active again", start=start)
        log = srv.text()[start:]
        periods = [tuple(int(x) for x in m) for m in
                   re.findall(r"background submit \(until \w+\): commits=(\d+) refused=(\d+) exempt=(\d+)", log)]
        r["bg_periods"] = periods
        r["bg_commits"] = sum(c + x for c, _, x in periods)
        r["hook_fired"] = re.findall(r"app state 2 at this commit \(([^)]*)\)", log)[:1]
        me = re.search(r"decode step at (\d+) interrupted by the app lifecycle; session kept at the last committed "
                       r"token \((\d+) tokens; ([^)]*)\)", log)
        r["engine_keep"] = [int(me.group(1)), int(me.group(2)), me.group(3)] if me else None
        r["engine_not_kept"] = re.findall(r"decode step at \d+ interrupted; ([^\n]*)", log)[:1]
        mk = re.search(r"session kept at (\d+) tokens \(last committed token\)", log)
        r["server_kept"] = int(mk.group(1)) if mk else None
        r["dropped"] = "session dropped" in log
        mc = re.search(r"stopped after (\d+) tokens: app in background", log)
        r["completion"] = int(mc.group(1)) if mc else None
        r["want_tokens"] = ref["prompt_tokens"] + r["completion"] if mc else None
        # the dropped cycle's 2-row verify crossed a 4-token block boundary
        r["crosses_block"] = r["want_tokens"] is not None and (r["want_tokens"] + 2) // 4 > r["want_tokens"] // 4
        ms_ = re.search(r"app background kv save: (\S+) tokens=(\d+)", log)
        r["bg_save"] = [ms_.group(1), int(ms_.group(2))] if ms_ else None
        r["text_prefix_of_ref"] = ref["text"].startswith(text) and len(text) > 0
        r["paging_on"] = "KV paging on:" in srv.text()
        mp = re.search(r"KV paging at the decode rollback: block writes so far (\d+), offline blocks (\d+); "
                       r"blocks at/after the boundary: (\d+) resident, (\d+) stored", log)
        r["paging_at_rollback"] = [int(x) for x in mp.groups()] if mp else None
        shutil.copytree(kv, tmp / f"{tag}-kv-after")   # the reload's store (it adds its own entries)
        shutil.copytree(kv, tmp / f"{tag}-kv-saved")   # pristine, for the payload comparison
        (tmp / f"{tag}.text").write_text(text)
        # the token ids the kept session holds: the prompt's, then each committed cycle's
        # (DS4_QWEN4_SPEC_TRACE: "token T" at pos, + "draft D" at pos+1 when accepted)
        prompt_ids = json.loads((tmp / f"{tag}.ids").read_text().splitlines()[0])["ids"]
        gen = {}
        for m in re.finditer(r"ds4: spec pos (\d+) token (-?\d+) (?:draft (-?\d+) (accept|reject)|plain)", log):
            p0 = int(m.group(1))
            gen[p0] = int(m.group(2))
            if m.group(4) == "accept":
                gen[p0 + 1] = int(m.group(3))
        want = r["want_tokens"]
        kept_ids = prompt_ids + [gen.get(p) for p in range(len(prompt_ids), want or 0)]
        # the cycle that committed the boundary: "pos want-2 ... accept" or "pos want-1 ... plain"
        r["last_step"] = next((m.group(4) or "plain" for m in re.finditer(
            r"ds4: spec pos (\d+) token (-?\d+) (?:draft (-?\d+) (accept|reject)|plain)", log)
            if want and int(m.group(1)) + (2 if m.group(4) == "accept" else 1) == want), None)
        r["exact_ref"] = r["last_step"] in ("accept", "plain")
        want_cont, cont_ids = dk_cont_reference(args, tmp, text, cont_cache)
        # does the partial answer re-tokenize to the generated ids (the kv-off reference then
        # sees exactly the kept tokens)?
        r["retokenizes_same"] = want is not None and cont_ids[:want] == kept_ids
        if not r["retokenizes_same"] and want:
            d = next((i for i in range(want) if i >= len(cont_ids) or cont_ids[i] != kept_ids[i]), None)
            r["retokenize_diff"] = [d, kept_ids[d:d + 4] if d is not None else None,
                                    cont_ids[d:d + 4] if d is not None else None]
        r["kvoff_ref"] = want_cont[:60]
        st2, text2, _, _ = request(srv.url, dk_continue(text), DK_CONT)
        r["inproc_ok"] = st2 == 200
        r["inproc_text"] = text2[:60]
    finally:
        srv.kill()   # iOS terminates the suspended app
    reload_kv = tmp / f"{tag}-kv-after"
    if mode == "blknostore":
        reload_kv = tmp / f"{tag}-kv-empty"
        reload_kv.mkdir()
    srv = Server(args.server, args.model, tmp / f"{tag}-reload.log",
                 {"DS4_LOCK_FILE": str(tmp / f"{tag}-r.lock")},
                 ("--kv-disk-dir", str(reload_kv), "--kv-disk-space-mb", "16384"))
    try:
        st3, text3, _, _ = request(srv.url, dk_continue(text), DK_CONT)
        mh = re.search(r"kv cache hit text[^\n]* tokens=(\d+)", srv.text())
        r["reload_hit_tokens"] = int(mh.group(1)) if mh else None
        r["reload_ok"] = st3 == 200
        r["reload_text"] = text3[:60]
    finally:
        srv.stop()
    want = r["want_tokens"]
    # references: (1) exact: the same decode steps uninterrupted, then the continue turn in
    # that process; (2) kv-off: a fresh process that prefills the whole continue prompt
    # (informational when the kept tokens came from decode steps: prefill and decode kernels
    # differ in the last bits, see the "off" run, whose own reload from the 706-token cold
    # entry differs from it too)
    ex = dk_exact_reference(args, tmp, tag, r["completion"], text) if r["completion"] else \
        {"first_same": False, "cont": None, "save": None, "kv": None}
    r["exact_first_same"] = ex["first_same"]
    r["exact_save"] = ex["save"]
    # the kept session's stored payload == the uninterrupted session's at the same token count
    # (recurrent state, K/V, MTP fields: byte for byte, except the header timestamps)
    run_files = kv_files(tmp / f"{tag}-kv-saved")
    r["kv_entries"] = [p.name[:12] for p in run_files]
    r["kept_entry_same"] = bool(ex["kv"]) and len(run_files) > 0 and all(
        (ex["kv"] / p.name).exists() and same_entry(p, ex["kv"] / p.name) for p in run_files)
    r["exact_ref"] = r["exact_ref"] and ex["first_same"]
    r["exact_cont"] = (ex["cont"] or "")[:60]
    r["inproc_equal"] = r["inproc_ok"] and text2 == ex["cont"]
    r["reload_equal"] = r["reload_ok"] and text3 == ex["cont"]
    r["inproc_eq_reload"] = r["inproc_ok"] and r["reload_ok"] and text2 == text3
    r["kvoff_inproc_equal"] = r["inproc_ok"] and text2 == want_cont
    r["kvoff_reload_equal"] = r["reload_ok"] and text3 == want_cont
    # with an inexact partition (the step before the boundary rejected its draft) only the
    # self-consistency of the kept state is required (same process == reloaded payload)
    cont_ok = (r["inproc_equal"] and r["reload_equal"] and r["kept_entry_same"]) if r["exact_ref"] \
        else r["inproc_eq_reload"]
    common = (r["finish"] == "background" and r["bg_commits"] == 0 and r["text_prefix_of_ref"]
              and cont_ok and (not hook or bool(r["hook_fired"])))
    # the fresh process loads the kept entry when the continue prompt re-tokenizes to the kept
    # tokens.  When it does not (Qwen4's renderer trims the echoed answer: a boundary token " "
    # before a digit is dropped), the kept entry's text is not a prefix of the new prompt and
    # must NOT load: an older entry at or before the first differing token is the right hit.
    hit = r["reload_hit_tokens"]
    d = None
    if r["retokenizes_same"]:
        r["reload_hit_rule"] = "strict"
        r["reload_hit_ok"] = hit == want
    else:
        r["reload_hit_rule"] = "diverged"
        d = (r.get("retokenize_diff") or [None])[0]
        r["reload_hit_ok"] = hit is not None and d is not None and hit <= d
    kept_but_hit = (want is not None and r["engine_keep"] is not None and r["engine_keep"][1] == want
                    and r["server_kept"] == want and not r["dropped"] and r["bg_save"] == ["stored", want])
    kept_ok = kept_but_hit and r["reload_hit_ok"]
    # the blknostore known-bad must fail on the hit check alone (its reload re-prefills
    # everything, so its continuation is not required to match the decode-built reference)
    common_inproc = (r["finish"] == "background" and r["bg_commits"] == 0 and r["text_prefix_of_ref"]
                     and r["inproc_equal"] and r["kept_entry_same"] and r["reload_ok"]
                     and (not hook or bool(r["hook_fired"])))
    r["ok_but_hit"] = bool(common_inproc and kept_but_hit and not r["reload_hit_ok"])
    print(f"decodekeep {tag}: reload hit rule={r['reload_hit_rule']} hit={hit} want={want} "
          f"first_diff={d} hit_ok={r['reload_hit_ok']}", flush=True)
    if mode == "direct":
        # handshakes on: a refused handshake flush can leave its job queued (GPU not idle): then the
        # old drop, cleanly (nothing stored at the boundary, answers still right)
        drop_ok = (r["server_kept"] is None and r["dropped"] and
                   (r["bg_save"] is None or r["bg_save"][0] != "stored"))
        r["outcome"] = "kept" if kept_ok else "dropped" if drop_ok else "bad"
        r["ok"] = bool(common and (kept_ok or drop_ok))
    else:
        r["ok"] = bool(common and kept_ok and (r["crosses_block"] if mode in ("blk", "blkmid") else True))
    print(json.dumps({"decodekeep": r}), flush=True)
    if os.environ.get("DS4_BG_GATE_KEEP_TMP") != "1":   # this run's KV stores (logs stay until exit)
        for d in (f"{tag}-kv", f"{tag}-kv-after", f"{tag}-kv-saved", f"{tag}-exact-kv", f"{tag}-exact-kv-after",
                  f"{tag}-kv-empty"):
            shutil.rmtree(tmp / d, ignore_errors=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", default="prefill,decode,helper,capshrink,capgrow")
    ap.add_argument("--known-bad", action="store_true")
    ap.add_argument("--bgfail", action="store_true")
    ap.add_argument("--hsrace", action="store_true")
    ap.add_argument("--no-gate", action="store_true", help="skip the gate-on cases")
    ap.add_argument("--chunksave", action="store_true", help="background chunk save scenarios only")
    ap.add_argument("--chunksave-runs", default="gate:3,gate:9,bgfail:3,bad:3,badstate:3,off:3")
    ap.add_argument("--cs-lines", type=int, default=0, help="chunksave prompt: this many filler lines (~37 tokens each)")
    ap.add_argument("--app-config", action="store_true",
                    help="-c 131072 + DS4_QWEN4_KV_POOL_BLOCKS=4096 (the app engine above 16K context)")
    ap.add_argument("--hstail", action="store_true", help="chunksave: background in a final chunk of 2 tokens")
    ap.add_argument("--hsleak", action="store_true", help="handshake-2 slot leak + failure recovery only")
    ap.add_argument("--hsleak-iters", type=int, default=6)
    ap.add_argument("--decodekeep", action="store_true", help="background decode keep scenarios only")
    ap.add_argument("--dk-runs", default=DK_RUNS)
    ap.add_argument("--dk-lines", type=int, default=0, help="decodekeep prompt: this many filler lines")
    ap.add_argument("--ref-server", help="decodekeep references (uninterrupted / kv-off runs) on this binary, "
                    "e.g. fork main's ds4-server (default --server)")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="ds4-bggate-"))
    print(f"logs in {tmp}", flush=True)
    # the temp dir holds KV stores (tens of GiB on long prompts): removed on exit, also on
    # failure; DS4_BG_GATE_KEEP_TMP=1 keeps it for debugging
    if os.environ.get("DS4_BG_GATE_KEEP_TMP") != "1":
        import atexit
        atexit.register(lambda: (shutil.rmtree(tmp, ignore_errors=True),
                                 print(f"removed {tmp} (DS4_BG_GATE_KEEP_TMP=1 keeps it)", file=sys.stderr)))
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if a.app_config:
        global CTX, CS_PROMPT
        CTX = 131072
        APP_ENV["DS4_QWEN4_KV_POOL_BLOCKS"] = "4096"
    if a.cs_lines:
        CS_PROMPT = [SYS, {"role": "user", "content": long_text(a.cs_lines, "P") + "\n\nSummarize the ledger in one sentence."}]
    if a.hsleak:
        summary = {"logs": str(tmp)}
        good = run_hsleak(a, tmp, "hsleak", a.hsleak_iters, {})
        print(json.dumps({"hsleak": {k: v for k, v in good.items() if k != "iters"}}), flush=True)
        bad = run_hsleak(a, tmp, "hsleak-bad", a.hsleak_iters, {"DS4_TEST_QWEN_IOS_EXPERT_SLOT_LEAK": "1"})
        print(json.dumps({"hsleak_bad": {k: v for k, v in bad.items() if k != "iters"}}), flush=True)
        lf = run_loadfail(a, tmp, "loadfail", {})
        print(json.dumps({"loadfail": lf}), flush=True)
        lfb = run_loadfail(a, tmp, "loadfail-bad", {"DS4_TEST_QWEN_IOS_EXPERT_SLOT_LEAK": "1"})
        print(json.dumps({"loadfail_bad": lfb}), flush=True)
        rec = run_hsrecover(a, tmp, "hsrecover", {})
        print(json.dumps({"hsrecover": rec}), flush=True)
        sticky = run_hsrecover(a, tmp, "hsrecover-sticky", {"DS4_TEST_QWEN4_HS_STICKY_FAIL": "1"})
        print(json.dumps({"hsrecover_sticky": sticky}), flush=True)
        summary.update(hsleak=good, hsleak_bad=bad, loadfail=lf, loadfail_bad=lfb, hsrecover=rec, hsrecover_sticky=sticky)
        # the good runs must pass, each known-bad must fail its check; the
        # scenario must really have hit a refused flush (else it tests nothing)
        # (the background scenario's known-bad is reported, not required: whether
        # the refused flush lands inside a layer's load is timing; the
        # deterministic load-failure scenario carries the leak's known-bad)
        ok = (good["clean"] and good["refused"] and good["bg_stops"] >= a.hsleak_iters // 2
              and lf["clean"] and not lfb["clean"] and lfb["forced"] >= 2
              and rec["recovered"] and not sticky["recovered"] and sticky["forced"])
        summary["pass"] = ok
        print(json.dumps(summary, indent=1))
        if ok and not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(0 if ok else 1)
    if a.decodekeep:
        if a.dk_lines:
            global DK_LINES
            DK_LINES = a.dk_lines
        ref = dk_reference(a, tmp)
        pts = dk_points(ref)
        snaps = sorted(ref["snap_ms"][1:])   # the first one allocates the snapshot set
        summary = {"logs": str(tmp), "ctx": CTX, "prompt_tokens": ref["prompt_tokens"], "points": pts,
                   "cycles": len(ref["outcomes"]),
                   "accept_cycles": sum(o == "accept" for o in ref["outcomes"]),
                   "reject_cycles": sum(o == "reject" for o in ref["outcomes"]),
                   "commits_per_cycle_median": sorted(ref["commits"])[len(ref["commits"]) // 2] if ref["commits"] else None,
                   "snapshot_ms": {"n": len(snaps), "median": snaps[len(snaps) // 2] if snaps else None,
                                   "p90": snaps[int(len(snaps) * 0.9)] if snaps else None,
                                   "max": snaps[-1] if snaps else None},
                   "decodekeep": []}
        print(json.dumps({k: v for k, v in summary.items() if k != "decodekeep"}), flush=True)
        cont_cache = {}
        ok = True
        seen = {}
        for mode in a.dk_runs.split(","):
            seen[mode] = seen.get(mode, -1) + 1
            r = run_decodekeep(a, tmp, ref, mode, pts.get(mode), cont_cache, seen[mode])
            summary["decodekeep"].append(r)
            # good runs must pass; each known-bad must fail
            if mode == "blknostore":   # known-bad: fails, and only on the reload hit
                ok = ok and not r["ok"] and r["ok_but_hit"]
            else:
                ok = ok and (not r["ok"] if mode in ("bad", "badstate", "off", "leak") else r["ok"])
        summary["pass"] = ok
        print(json.dumps(summary, indent=1))
        sys.exit(0 if ok else 1)
    if a.chunksave:
        summary = {"logs": str(tmp), "ctx": CTX, "chunksave": []}
        ok = True
        if a.hstail:
            msgs, n = tail_prompt(a, tmp)
            base_text = cs_baseline(a, tmp, msgs, "cs-tail-baseline")
            r = run_chunksave(a, tmp, base_text, "hstail", n // 512, msgs)
            summary["chunksave"].append(r)
            ok = r["ok"]
        else:
            base_text = cs_baseline(a, tmp, cs_prompt())
            print(json.dumps({"cs_baseline": base_text[:60]}), flush=True)
        for spec in ([] if a.hstail else a.chunksave_runs.split(",")):
            mode, k = spec.split(":")
            r = run_chunksave(a, tmp, base_text, mode, int(k))
            summary["chunksave"].append(r)
            # good runs must pass; each known-bad must fail
            ok = ok and (r["ok"] if mode in ("gate", "bgfail") else not r["ok"])
        summary["pass"] = ok
        print(json.dumps(summary, indent=1))
        sys.exit(0 if ok else 1)
    base = run_baseline(a, tmp)
    print(json.dumps({"baseline": {k: v[:60] for k, v in base.items()}}), flush=True)
    summary = {"logs": str(tmp)}
    ok = True
    cases = set(a.cases.split(","))
    if not a.no_gate:
        g = run_gate(a, tmp, base, True, cases)
        summary["gate"] = g
        ok = ok and all(r["ok"] for r in g.values()) and len(g) == len(cases)
    if a.known_bad:
        kb = run_gate(a, tmp, base, False, cases & {"prefill", "decode"})
        summary["known_bad"] = kb
        kb_failed = any(r["commits"] > 0 for r in kb.values())
        summary["known_bad_failed_as_expected"] = kb_failed
        ok = ok and kb_failed
    if a.hsrace:
        hr = run_hsrace(a, tmp, base)
        summary["hsrace"] = hr
        ok = ok and hr["ok"]
    if a.bgfail:
        bf = run_bgfail(a, tmp, base)
        summary["bgfail"] = bf
        ok = ok and bf["ok"] and bf.get("corrupt_caught") is not False
        fa = run_bgfail_active(a, tmp)
        summary["bgfail_active"] = fa
        ok = ok and fa["ok"]
    summary["pass"] = ok
    print(json.dumps(summary, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
