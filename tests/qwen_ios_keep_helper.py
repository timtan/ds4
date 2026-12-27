"""qwen_ios "ds4_keep_helper" / "ds4_slot_strict" gates on a real model (Mac).  Every part is its own GPU-lock hold:

  gpulock.py python3 tests/qwen_ios_keep_helper.py --server ds4-server --model M --out D --part facts   (also runs on a server without the two fields)
  ... --part keep | strict | cut | stops
  shasum -a 256 M > D/model.sha256   # once, before the parts
  python3 tests/qwen_ios_keep_helper.py --out D --judge     # no GPU; exit 0 = every check passed, a missing part or number fails

A sub-agent job ("ds4_slot": 1) is cut by its client while it reads or writes, a main turn runs, the job is sent again.
facts:  what a cut costs without the new fields: where a cut read resumes, what a cut write re-reads, how soon the worker
        is free, whether max_tokens 0 only reads, whether the fixed text comes back from its prefix file.
cut:    the main conversation cut while it reads (max_tokens 0, its system prompt loaded from the prefix file), then the same
        request, and in a second conversation the next turn at once (the user interrupts): against runs that were never cut.
        OLD, known-bad: nothing is kept (DS4_QWEN_IOS_BG_CHUNK_SAVE=0) | NOSTOP,
        known-bad: the resumed read skips the stop of the cold checkpoint (other chunks) | PERTURB, known-bad: what is kept is not what was read.
stops:  the same for every other place a first read can be cut, SCUT against SWHOLE: in the last chunk before a stop (prefix, second
        prefix, cold checkpoint), in the last chunk of all, with another conversation or a killed app before the request comes
        again, and a cut second turn.  Each must also store the entries the uncut run stores.  Known-bad: run it on a server before
        this was fixed (ds4 9ad2475), the judge must fail: at_prefix, at_cold, evicted, killed, short.
keep:   KEEP main turns carry ds4_keep_helper | NOKEEP they do not (known-bad for the re-read) | ALONE the same main turns
        with no sub-agent | POLLUTE known-bad for "main is not changed".
strict: no helper can be made (DS4_QWEN_IOS_HELPER_NO_CAP=1): STRICT is answered 503 and main's state hash stays | LOOSE,
        known-bad, runs on main and changes it.
"""
import argparse, hashlib, http.client, json, re, shutil, signal, sys, threading, time
from pathlib import Path

import qwen_ios_prefix_kv as pk

CHUNK = 512
SYSTEM = ("You write one short Python program for the user's data. " + " ".join(
    f"Rule {i}: {r}" for i, r in enumerate([
        "the variable text already holds the user's latest message as one string, so never copy the data into the program.",
        "use only the standard library, and never open files, sockets or other programs.",
        "read every line, skip the lines that do not match, and count how many lines were skipped.",
        "strip currency signs, thousands separators and spaces before a number is converted.",
        "use Decimal for money and round only when a value is printed.",
        "print each total on its own line, with a label in the user's language.",
        "print the number of rows used, so that a missing row is visible.",
        "when two readings of the question are possible, print both and label them.",
        "when the input has no usable rows, print NO ROWS and stop.",
        "keep the program under forty lines, with plain names and no classes.",
        "do not print the input, a traceback, or any explanation of the program.",
        "answer with one code block that starts with the line # run and with nothing before or after it.",
        "dates may be written as year-month-day or month/day; treat a missing year as the current one.",
        "negative amounts are refunds; include them in totals and also list their sum separately.",
        "percentages are computed from unrounded totals and shown with one decimal place.",
        "sort groups by total from high to low, and break ties by name.",
    ], 1)))
SHOPS = ["market", "bakery", "pharmacy", "taxi", "books", "coffee", "hardware", "cinema"]


def bill(seed, rows):
    x, out = seed, []
    for i in range(rows):
        x = (x * 1103515245 + 12345) % 2**31
        out.append(f"2026-{1 + i // 28 % 12:02d}-{1 + i % 28:02d}, {SHOPS[x // 7 % 8]}, item {x % 97}, {x // 97 % 900 + 10}.{x // 13 % 100:02d}")
    return "\n".join(out)


def sub_messages(seed, rows=75):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": bill(seed, rows) + "\n\nWhat is the total per shop, and the grand total?"}]


def send(srv, messages, cut=None, slot=1, **body):
    """cut: None | ("read", n) hang up once n prompt chunks are done | ("log", text) once the server logs it | ("write", n) after n text pieces"""
    raw = json.dumps({"model": "qwen4-35b-a3b", "messages": messages, "stream": True, "stream_options": {"include_usage": True},
                      "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "top_k": 1, "top_p": 1, "min_p": 0,
                      "presence_penalty": 0, **body}, ensure_ascii=False).encode()
    off, t0 = srv.log_size(), time.time()
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=600)
    c.request("POST", "/v1/chat/completions", raw, {"Content-Type": "application/json"})
    sock, state = c.sock, {"cut": None}

    def hang_up():
        state["cut"] = time.time()
        sock.shutdown(2)

    def watch_read():   # the server logs a progress line per finished chunk
        while state["cut"] is None and time.time() - t0 < 120:
            log = srv.log_since(off)
            if cut[1] in log if cut[0] == "log" else len(re.findall(r"prefill chunk [1-9]\d*/", log)) >= cut[1]:
                return hang_up()
            time.sleep(0.01)

    if cut and cut[0] in ("read", "log"):
        threading.Thread(target=watch_read, daemon=True).start()
    status, route, text, usage, first, pieces, error = None, None, "", {}, None, 0, ""
    try:
        r = c.getresponse()
        status, route = r.status, r.getheader("X-Ds4-Helper")
        if status != 200:
            error = r.read().decode(errors="ignore")
        for line in r if status == 200 else ():
            line = line.decode(errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    first = first or time.time() - t0
                    text, pieces = text + piece, pieces + 1
            if cut and cut[0] == "write" and pieces >= cut[1]:
                hang_up()
                break
    except (OSError, http.client.HTTPException):
        if state["cut"] is None:
            raise
    c.close()
    freed = None
    if state["cut"]:
        while time.time() - state["cut"] < 60:
            if f"job done slot={slot}" in srv.log_since(off):
                freed = time.time() - state["cut"]
                break
            time.sleep(0.005)
    else:
        time.sleep(0.1)
    log = srv.log_since(off)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"status": status, "route": route, "text": text, "prompt": usage.get("prompt_tokens"), "cached": cached,
            "completion": usage.get("completion_tokens"), "first_s": first, "total_s": time.time() - t0, "error": error,
            "stored": re.findall(r"kv cache stored tokens=(\d+) trimmed=\d+ reason=(\w+)", log), "kept": re.findall(r"session kept at (\d+) tokens", log),
            "chunks": [int(x) for x in re.findall(r"prefill chunk ([1-9]\d*)/", log)], "start": re.findall(r"ctx=(\d+)\.\.\d+:\d+ prompt start", log),
            "was_cut": state["cut"] is not None, "freed_s": freed, "pieces": pieces,
            "lh": re.findall(r"^LH \d+ \d+ ([0-9a-f]{16})$", log, re.M),
            "ending": re.findall(r"helper on demand: ending \((.*?)\)", log), "created": log.count("helper on demand: created")}


def sub(srv, seed, cut=None, **body):
    return send(srv, sub_messages(seed), cut, ds4_slot=1, max_tokens=160, **body)


class Arm:
    def __init__(self, a, name, env=None, idle=4):
        d = a.out / f"kv-{name}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        self.idle, self.name = idle, name
        self.srv = pk.Server(a.server, d, a.out / f"{name}.log", {"DS4_QWEN_IOS_HELPER_IDLE_S": str(idle), **(env or {})})

    def __enter__(self):
        return self.srv

    def __exit__(self, *_):
        self.srv.stop()


def show(name, r):
    print(f"{name}: status={r['status']} route={r['route']} prompt={r['prompt']} cached={r['cached']} out={r['completion']} "
          f"cut={r['was_cut']} freed={r['freed_s']} total={r['total_s']:.2f} ending={r['ending']}", flush=True)


def part_facts(a):
    R, idle = {}, 4

    def go(name, r):
        R[name] = r
        show(name, r)
    with Arm(a, "FACTS", idle=idle) as srv:
        fresh = lambda: time.sleep(idle + 2.5)   # the idle helper is gone: the next job starts from the prefix file
        go("first", sub(srv, 1)); fresh()
        go("other_data", sub(srv, 2)); fresh()
        for i in (1, 2):
            go(f"read_cut{i}", sub(srv, 1, ("read", i)))
            go(f"read_again{i}", sub(srv, 1)); fresh()
        for i, n in ((1, 20), (2, 60)):
            go(f"write_cut{i}", sub(srv, 1, ("write", n)))
            go(f"write_again{i}", sub(srv, 1)); fresh()
        chat = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": bill(5, 60) + "\nTotal per shop?"}]
        go("read_only", send(srv, chat, max_tokens=0))
        go("after_read_only", send(srv, chat + [{"role": "assistant", "content": "好。"},
                                                {"role": "user", "content": "Say hello in one word."}], max_tokens=16))
    return R


MAIN = [{"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "I run a small shop near the station. Give me two short tips for a rainy week."}]
NEXT = ["Which of the two would you try first, and why?", "Write a one-line sign for the door.",
        "Explain in four sentences how to plan the staff for such a week."]


def main_turn(srv, chat, i, **body):
    """the next turn of the main conversation (chat grows by the answer)"""
    if i:
        chat.append({"role": "user", "content": NEXT[i - 1]})
    r = send(srv, chat, max_tokens=(48, 48, 48, 160)[i], **body)
    chat.append({"role": "assistant", "content": r["text"]})
    return r


def keep_arm(a, name, keep, env=None):
    """main0 | sub (not cut), helper gone | sub cut reading, main1, sub again | sub cut writing, main2, sub again | main3 (longer than the idle limit), sub again"""
    R, chat, body, idle = {}, [], {"ds4_keep_helper": True} if keep else {}, 2

    def go(key, r):
        R[key] = r
        show(f"{name} {key}", r)
    with Arm(a, name, env, idle) as srv:
        strict = {"ds4_slot_strict": True}
        go("main0", main_turn(srv, chat, 0, **body))
        go("whole", sub(srv, 1, **strict)); time.sleep(idle + 2.5)
        go("read_cut", sub(srv, 1, ("read", 2), **strict))
        go("main1", main_turn(srv, chat, 1, **body))
        go("read_again", sub(srv, 1, **strict)); time.sleep(idle + 2.5)
        go("write_cut", sub(srv, 1, ("write", 30), **strict))
        go("main2", main_turn(srv, chat, 2, **body))
        go("write_again", sub(srv, 1, **strict))
        go("main3", main_turn(srv, chat, 3, **body))
        go("after_long_main", sub(srv, 1, **strict)); time.sleep(idle + 2.5)
        go("after_idle", sub(srv, 1, **strict))
    return R


def part_keep(a):
    R = {"KEEP": keep_arm(a, "KEEP", True), "NOKEEP": keep_arm(a, "NOKEEP", False),
         "POLLUTE": keep_arm(a, "POLLUTE", True, {"DS4_QWEN_IOS_TEST_POLLUTE_MAIN": "1"}), "ALONE": {}}
    chat = []
    with Arm(a, "ALONE") as srv:
        for i in range(4):
            R["ALONE"][f"main{i}"] = main_turn(srv, chat, i)
            show(f"ALONE main{i}", R["ALONE"][f"main{i}"])
    return R


def cut_arm(a, name, cut, env=None):
    """warm (writes the prefix file) | [cut] A again | [cut] B, the user interrupts: B's next turn | the sub-agent [cut] again"""
    R, C = {}, ("read", 2) if cut else None

    def go(key, r):
        R[key] = r
        show(f"{name} {key}", r)
    chat = lambda seed: [{"role": "system", "content": SYSTEM}, {"role": "user", "content": bill(seed, 75) + "\nTotal per shop?"}]
    turn = lambda seed: chat(seed) + [{"role": "assistant", "content": "好。"}, {"role": "user", "content": "First explain in two sentences what a refund is."}]
    with Arm(a, name, env) as srv:
        go("warm", send(srv, chat(7), max_tokens=0))
        for key, msgs, first in (("same", chat(8), chat(8)), ("next", turn(9), chat(9))):
            if cut:
                go(f"{key}_cut", send(srv, first, C, max_tokens=0, slot=0))
            go(key, send(srv, msgs, max_tokens=96))
        go("sub_warm", sub(srv, 2)); time.sleep(6.5)
        if cut:
            go("sub_cut", sub(srv, 1, C))
        go("sub", sub(srv, 1))
    log = (a.out / f"{name}.log").read_text(errors="ignore")
    R["discarded"], R["perturbed"] = log.count("discarded reason=prefill-failed"), log.count("kept session perturbed")
    return R


def part_cut(a):
    return {"CUT": cut_arm(a, "CUT", True), "WHOLE": cut_arm(a, "WHOLE", False),
            "OLD": cut_arm(a, "OLD", True, {"DS4_QWEN_IOS_BG_CHUNK_SAVE": "0"}),
            "NOSTOP": cut_arm(a, "NOSTOP", True, {"DS4_TEST_KV_PREFIX_NO_COLD": "1"}),
            "PERTURB": cut_arm(a, "PERTURB", True, {"DS4_QWEN_IOS_TEST_PERTURB_KEPT": "1"})}


def stops_arm(a, name, cut):
    R = {}

    def go(key, r):
        R[key] = r
        show(f"{name} {key}", r)
        print("   ", {k: r[k] for k in ("start", "chunks", "kept", "stored")}, flush=True)
    sys_ = lambda tag: {"role": "system", "content": f"[{tag}] " + SYSTEM}   # its own prefix entry
    user = lambda seed, rows=75, head="": {"role": "user", "content": head + bill(seed, rows) + "\nTotal per shop?"}
    other = [sys_("other"), user(11)]

    def case(srv, key, msgs, where, between=None, **body):
        if cut:
            go(f"{key}_cut", send(srv, msgs, where, slot=0, **{"max_tokens": 0, **body}))
        if between:
            go(f"{key}_between", send(srv, between, max_tokens=0))
        go(key, send(srv, msgs, max_tokens=64, **body))
    with Arm(a, name) as srv:
        # the chunk that ends at the prefix entry is running: the stop is seen at the cold checkpoint's sync
        case(srv, "at_prefix", [sys_("a"), user(21)], ("log", "kv cache prefix points"))
        # the same with a second prefix entry behind it (the text the client names)
        fixed = "\n".join(f"Shop note {i}: {s} closes at {9 + i} and refunds within {i + 3} days." for i, s in enumerate(SHOPS * 4)) + "\n"
        case(srv, "at_prefix2", [sys_("b"), user(22, 60, fixed)], ("log", "kv cache prefix points"), ds4_fixed_prefix=fixed)
        # loaded from the prefix entry; the chunk that ends at the cold checkpoint is running
        case(srv, "at_cold", [sys_("a"), user(23)], ("read", 3))
        # another conversation takes the session before the request comes again
        case(srv, "evicted", [sys_("a"), user(24)], ("read", 2), other)
        # a prompt whose cold checkpoint is the whole prompt; its last chunk is running
        case(srv, "short", [sys_("a"), user(25, 25)], ("read", 1))
        # a second turn, cut and sent again: not a first turn, no stops of one
        chat = [sys_("a"), user(26, 20)]
        r = send(srv, chat, max_tokens=24)
        go("turn1", r)
        case(srv, "turn2", chat + [{"role": "assistant", "content": r["text"]}, user(27)], ("read", 2))
    # cut, then the app goes to the background (the session is saved) and is killed; a new process, the same store
    arm = Arm(a, name + "-app", {"DS4_TEST_APP_BG": "sig,60000"})
    msgs = [sys_("a"), user(28)]
    go("killed_warm", send(arm.srv, [sys_("a"), user(29)], max_tokens=0))
    if cut:
        go("killed_cut", send(arm.srv, msgs, ("read", 2), max_tokens=0, slot=0))
        arm.srv.proc.send_signal(signal.SIGUSR1)
        for _ in range(200):
            if "app background kv save: " in arm.srv.log_since(0):
                break
            time.sleep(0.1)
    arm.srv.proc.kill()
    arm.srv.proc.wait()
    srv = pk.Server(a.server, a.out / f"kv-{name}-app", a.out / f"{name}-app2.log", {})
    go("killed", send(srv, msgs, max_tokens=64))
    srv.stop()
    R["discarded"] = sum((a.out / f"{name}{x}.log").read_text(errors="ignore").count("discarded reason=prefill-failed") for x in ("", "-app", "-app2"))
    return R


def part_stops(a):
    return {"SCUT": stops_arm(a, "SCUT", True), "SWHOLE": stops_arm(a, "SWHOLE", False)}


def part_strict(a):
    R = {}
    for name, strict in (("STRICT", {"ds4_slot_strict": True}), ("LOOSE", {})):
        chat, r = [], {}
        with Arm(a, name, {"DS4_QWEN_IOS_HELPER_NO_CAP": "1", "DS4_QWEN_IOS_TEST_HASH_MAIN": "1"}) as srv:
            r["main0"] = main_turn(srv, chat, 0)
            r["sub"] = sub(srv, 1, **strict)
            r["main1"] = main_turn(srv, chat, 1)
        # written after the answer was sent: read from the whole log, not the job's window
        r["sub"]["hash"] = re.findall(r"TEST main state hash around (.*?): ([0-9a-f]+) -> ([0-9a-f]+) (\w+)", (a.out / f"{name}.log").read_text(errors="ignore"))
        for k, v in r.items():
            show(f"{name} {k}", v)
        print(name, "main hash:", r["sub"]["hash"], flush=True)
        R[name] = r
    return R


def judge(out):
    bad, n = [], 0

    def check(name, ok, got=""):
        nonlocal n
        n += 1
        print(("ok    " if ok else "FAIL  ") + name, got, flush=True)
        if not ok:
            bad.append(name)
    parts = {}
    for p in ("facts", "keep", "strict", "cut", "stops"):
        f = out / f"{p}.json"
        if not f.exists():
            check(f"part {p} was run", False)
            continue
        parts[p] = json.loads(f.read_text())
    if len({(p["model"], p["server_sha256"]) for p in parts.values()}) > 1:
        check("every part used the same model and server", False)
    same = lambda x, y: x["text"] == y["text"] and x["text"] != "" and x["lh"][-1:] == y["lh"][-1:] and len(x["lh"]) > 0
    resumes = lambda r, base: r["cached"] is not None and r["cached"] > base and (r["cached"] - base) % CHUNK == 0
    if "facts" in parts:
        F = parts["facts"]["runs"]
        base = F["other_data"]["cached"] or 0
        check("facts: the fixed text comes back from its prefix file", base > 256, base)
        for i in (1, 2):
            check(f"facts: cut {i} while reading was a cut, and resumes at a chunk boundary",
                  F[f"read_cut{i}"]["was_cut"] and F[f"read_cut{i}"]["pieces"] == 0 and resumes(F[f"read_again{i}"], base), F[f"read_again{i}"]["cached"])
            check(f"facts: cut {i} while writing re-reads all but the fixed text",
                  F[f"write_cut{i}"]["was_cut"] and F[f"write_again{i}"]["cached"] == base, F[f"write_again{i}"]["cached"])
            check(f"facts: the answers after both cuts {i} are the uncut one", all(same(F[k], F["first"]) for k in (f"read_again{i}", f"write_again{i}")))
        for k in ("read_cut1", "read_cut2", "write_cut1", "write_cut2"):
            check(f"facts: {k}: the worker was free", F[k]["freed_s"] is not None, F[k]["freed_s"])
        r, q = F["read_only"], F["after_read_only"]
        check("facts: max_tokens 0 writes nothing", r["status"] == 200 and r["completion"] == 0 and r["text"] == "", r["completion"])
        check("facts: the turn after it re-reads none of it", r["prompt"] and q["cached"] == r["prompt"], (r["prompt"], q["cached"]))
    if "keep" in parts:
        K, B, P, A = (parts["keep"]["runs"][k] for k in ("KEEP", "NOKEEP", "POLLUTE", "ALONE"))
        base = K["after_idle"]["cached"] or 0   # a new helper: the prefix file only
        check("keep: the idle limit still ends the helper", K["after_idle"]["created"] == 1 and base > 256, base)
        for k in ("read_cut", "write_cut"):
            check(f"keep: {k} was a cut in the named phase", all(x[k]["was_cut"] and (x[k]["pieces"] > 0) == (k == "write_cut") for x in (K, B)))
        check("keep: cut reading, a main turn, sent again: nothing read before is read again", resumes(K["read_again"], base) and K["read_again"]["created"] == 0,
              (K["read_again"]["cached"], K["read_again"]["created"]))
        check("keep: known-bad without the field reads it again", B["read_again"]["cached"] == base and B["read_again"]["created"] == 1, B["read_again"]["cached"])
        check("keep: cut writing: the same helper goes on", K["write_again"]["created"] == 0 and B["write_again"]["created"] == 1)
        check("keep: a main turn longer than the idle limit does not end the helper",
              K["main3"]["total_s"] > 2 and K["after_long_main"]["created"] == 0 and B["after_long_main"]["created"] == 1, round(K["main3"]["total_s"], 2))
        check("keep: every sub-agent answer is the uncut one", all(same(K[k], K["whole"]) for k in ("read_again", "write_again", "after_idle")))
        check("keep: every sub-agent job ran on the helper", all(K[k]["route"] == "helper" for k in ("whole", "read_again", "write_again", "after_long_main", "after_idle")))
        mains = [f"main{i}" for i in range(4)]
        check("keep: main answers as with no sub-agent", all(same(K[m], A[m]) and K[m]["cached"] == A[m]["cached"] for m in mains))
        check("keep: known-bad: a polluted main is seen", not all(same(P[m], A[m]) for m in mains))
    if "strict" in parts:
        S, L = parts["strict"]["runs"]["STRICT"], parts["strict"]["runs"]["LOOSE"]
        check("strict: answered 503", S["sub"]["status"] == 503 and "helper session unavailable" in (S["sub"]["error"] or ""), S["sub"]["error"])
        check("strict: main's state is untouched", [h[3] for h in S["sub"]["hash"]] == ["equal"], S["sub"]["hash"])
        check("strict: main's next turn reads on", S["main1"]["cached"] > S["main0"]["prompt"], S["main1"]["cached"])
        check("strict: known-bad without the field changes main", L["sub"]["status"] == 200 and L["sub"]["route"] == "fallback" and
              [h[3] for h in L["sub"]["hash"]] == ["CHANGED"], L["sub"]["hash"])
        check("strict: known-bad: main then reads again", L["main1"]["cached"] < L["main0"]["prompt"], L["main1"]["cached"])
    if "cut" in parts:
        C, W, O, P, N = (parts["cut"]["runs"][k] for k in ("CUT", "WHOLE", "OLD", "PERTURB", "NOSTOP"))
        check("cut: known-bad: other chunks after the cut are seen", not same(N["same"], W["same"]) and not same(N["next"], W["next"]))
        for key in ("same", "next", "sub"):
            base = W[key]["cached"] or 0
            check(f"cut {key}: cut while reading; the uncut run loaded the prefix file", C[f"{key}_cut"]["was_cut"] and C[f"{key}_cut"]["pieces"] == 0 and base > 256, base)
            check(f"cut {key}: goes on at a chunk boundary", resumes(C[key], base), C[key]["cached"])
            check(f"cut {key}: every token as in the run that was not cut", same(C[key], W[key]) and C[key]["completion"] == W[key]["completion"])
            check(f"cut {key}: known-bad: nothing kept, all read again", O[key]["cached"] in (0, base) and O[f"{key}_cut"]["was_cut"], O[key]["cached"])
            check(f"cut {key}: known-bad: a changed kept session is seen", resumes(P[key], base) and P[key]["text"] != W[key]["text"], P[key]["cached"])
        check("cut: no prefix file was dropped; known-bad drops them", C["discarded"] == 0 and O["discarded"] > 0 and P["perturbed"] == 3, (C["discarded"], O["discarded"], P["perturbed"]))
    if "stops" in parts:
        C, W = parts["stops"]["runs"]["SCUT"], parts["stops"]["runs"]["SWHOLE"]
        entries = lambda *rs: sorted(x for r in rs for x in map(tuple, r["stored"]) if x[1] in ("prefix", "cold"))
        for key in ("at_prefix", "at_prefix2", "at_cold", "evicted", "short", "turn2", "killed"):
            c, r, w = C[f"{key}_cut"], C[key], W[key]
            check(f"stops {key}: cut while reading", c["was_cut"] and c["pieces"] == 0 and c["completion"] is None, (c["start"], c["chunks"]))
            read = r["prompt"] if key == "short" else int((c["kept"] or [0])[-1])
            check(f"stops {key}: goes on where it was cut", read > (w["cached"] or 0) and r["cached"] == read, (read, r["cached"], w["cached"]))
            check(f"stops {key}: every token as in the run that was not cut", same(r, w) and r["completion"] == w["completion"])
            check(f"stops {key}: the same prefix and cold entries", entries(c, r) == entries(w) and (key == "turn2" or any(x[1] == "cold" for x in entries(w))),
                  (entries(c, r), entries(w)))
        check("stops at_prefix: kept at the prefix stop itself", C["at_prefix_cut"]["kept"][-1:] == [x[0] for x in W["at_prefix"]["stored"] if x[1] == "prefix"][:1], C["at_prefix_cut"]["kept"])
        check("stops at_cold: kept at the cold stop itself", C["at_cold_cut"]["kept"][-1:] == [x[0] for x in W["at_cold"]["stored"] if x[1] == "cold"][:1], C["at_cold_cut"]["kept"])
        check("stops: no entry was dropped", C["discarded"] == 0, C["discarded"])
    print(f"{n - len(bad)}/{n} checks passed" + (f"; FAIL: {bad}" if bad else ""))
    return 1 if bad or len(parts) < 5 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server"); ap.add_argument("--model")
    ap.add_argument("--part", choices=("facts", "keep", "strict", "cut", "stops"))
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    if a.judge:
        return judge(a.out)
    if not (a.server and a.model and a.part):
        ap.error("--server, --model and --part, or --judge")
    a.out.mkdir(parents=True, exist_ok=True)
    pk.MODEL = a.model
    runs = {"facts": part_facts, "keep": part_keep, "strict": part_strict, "cut": part_cut, "stops": part_stops}[a.part](a)
    side = a.out / "model.sha256"   # hashed for this run (shasum -a 256), else the file beside the model
    side = side if side.exists() else Path(a.model + ".sha256")
    (a.out / f"{a.part}.json").write_text(json.dumps({
        "model": Path(a.model).name, "model_sha256": side.read_text().split()[0] if side.exists() else None, "model_bytes": Path(a.model).stat().st_size,
        "server_sha256": hashlib.sha256(Path(a.server).read_bytes()).hexdigest(), "runs": runs}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
