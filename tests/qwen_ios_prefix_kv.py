"""qwen_ios prefix KV gates on a real model (Mac).  Every part is its own GPU-lock hold:

  gpulock.py python3 tests/qwen_ios_prefix_kv.py --server ds4-server --model M --qwen-ios <checkout>/qwen_ios --out D --part main
  ... --part next | known | helper | helper-known | helper-swap | frame | holdout
  python3 tests/qwen_ios_prefix_kv.py --out D --judge          # no GPU; exit 0 = every check passed, a missing part fails

The requests are the app's (system prompt, quick tasks, agent, intent router), greedy, think off, app server args.
main:   P0 prefix KV off | P1 on | REF on, entries never loaded (same split, no disk) | P2 new process on P1's store
helper: the same three for "intent router on the helper, then the chat on main", plus HA (instructions in a system
        message), HF (no helper: the job runs on main and loads the helper's entry), HOFF (helper switch off)
next:   the next turn after a thinking answer, a stopped answer and a dead engine reads back as much as without prefix KV (the
        cold checkpoint of the first turn); known-bad DS4_TEST_KV_PREFIX_NO_COLD.  Only this part sees the call site.
known, helper-known, helper-swap: known-bads on copies of those stores, prefix files only: a request sent before would
        load its own cold checkpoint instead.  Each one also shows that it reached the changed file.  Lossless = P1 / P2 / H1 / H2 bit-identical to REF.
frame:  what may become a prefix file: only the system prompt and the text the client names (ds4_fixed_prefix).  F = the user's
        own words in every way that fooled the token comparison (the probes of review r2 among them); FREF = named texts that
        are not the start of the message; FBAD = a client that names the user's words (known-bad).
holdout: the router's answers on a labelled set with prefix KV off / on (reported, not judged).
"""
import argparse, hashlib, json, os, re, shutil, socket, struct, subprocess, sys, time, urllib.request
from pathlib import Path

import qwen_ios_kv_numerics

Q = MODEL = SYS = QT = AG_SYS = TOOLS_RAW = ROUTER = None


def load_sources(q, model):
    global Q, MODEL, SYS, QT, AG_SYS, TOOLS_RAW, ROUTER
    Q, MODEL = q, model
    SYS = (Q / "tests/fixtures/chat_system_prompt.txt").read_text()
    QT = json.loads((Q / "ios/src/quicktask_prompts.json").read_text())
    TOOLS_RAW = re.search(r'public static let toolsJSON = #"(.*?)"#', (Q / "ios/src/QwenAgent.swift").read_text()).group(1)
    AG_SYS = "\n\n".join([(Q / "ios/src/agent_base_system.txt").read_text().strip("\n"),
                          (Q / "ios/agent_defaults/AGENTS.md").read_text().strip(), skills()])
    src = (Q / "ios/src/QwenIntentRouter.swift").read_text()
    lit = re.search(r'func prompt\(_ message: String\) -> String \{\s*"""\n(.*?)\n\s*"""', src, re.S).group(1)
    ROUTER = "\n".join(l[8:] for l in lit.split("\n"))
    if ROUTER.count(ROUTER_HOLE) != 1:
        sys.exit("QwenIntentRouter.swift: the prompt is not in the expected form")


ROUTER_HOLE = "\\(SkillRouterPrompt.clipMessage(message))"


def skills():
    out = []
    for d in sorted((Q / "ios/agent_defaults/skills").iterdir()):
        t = (d / "SKILL.md").read_text()
        name = re.search(r"^name:\s*(.+)$", t, re.M).group(1).strip()
        desc = re.search(r"^description:\s*(.+)$", t, re.M).group(1).strip()
        out.append(f"- {name}: {desc}")
    return "Skills (read one with: sh cat skills/<name>/SKILL.md when you need it):\n" + "\n".join(out)


TEXTS = [
    "The city council met on Tuesday to discuss the new bus routes. After two hours of debate, members agreed to add three "
    "night lines that connect the university, the hospital and the train station. Residents had asked for later service for "
    "years, especially shift workers who finish after midnight. The new lines will start in March and run every twenty "
    "minutes until two in the morning. The council also approved a small fare increase for single tickets, while monthly "
    "passes stay the same price. Several members warned that the budget for next year is tight and that the night lines will "
    "be reviewed after six months, based on how many people use them. A survey will be sent to every household in the spring.",
    "Our team spent the last quarter rebuilding the data pipeline. The old system copied every table each night, which took "
    "almost six hours and often failed when a single source was late. The new design streams changes as they happen and "
    "keeps a small checkpoint for each source, so one late source no longer blocks the others. Reports that used to be ready "
    "at nine in the morning are now ready within minutes of the last change. The main risk we still see is schema drift: when "
    "a source adds a column without telling us, the stream pauses until someone approves the change. We plan to add automatic "
    "approval for new nullable columns next month, and to publish a short guide for source owners.",
    "The museum's new exhibition follows the history of paper, from early fibre sheets to modern recycled stock. Visitors start "
    "in a dim room with fragile samples behind glass, then move through a workshop where volunteers show how pulp is beaten, "
    "pressed and dried. A later section covers printing and the spread of cheap books, and the last room asks what paper means "
    "in a digital age, with a wall of letters written by local schoolchildren. The curators borrowed objects from four other "
    "museums and spent two years on research. Entry is free on the first Sunday of each month, and guided tours in English and "
    "Mandarin run every afternoon at three.",
]
IDS = ["3fa91c", "b07e42", "5d2c8a"]


def qt_messages(i, summarize_text=None, preamble_override=None, system=None):
    """-> messages, the fixed start of the user message (QwenQuickTaskCore.framePrefix)"""
    c, cf, t = QT["common"], QT["common"]["chat_frame"], QT["tasks"]["summarize"]
    rules = t["rules"].replace("{FORMAT}", t["formats"][t["default_format"]])
    extra = t.get("reminder_extra") or ""
    rem = cf["reminder"].replace("{TASK_REMINDER}", (" " + extra) if extra else "")
    mid = IDS[i % 3]
    rep = {"{PREAMBLE}": preamble_override or c["preamble"], "{RULES}": rules, "{REMINDER}": rem,
           "{TEXT_OPEN}": c["marker_open"].replace("{ID}", mid), "{TEXT_CLOSE}": c["marker_close"].replace("{ID}", mid),
           "{TEXT}": summarize_text or (TEXTS[i] if i < 3 else " ".join(TEXTS[i % 3].split(". ")[::-1]))}   # never sent before: no cold checkpoint
    s = cf["user_template"]
    out, rest = "", s
    while True:   # one-pass substitution, like QwenQuickTaskCore.subst
        hits = [(rest.find(k), k) for k in rep if rest.find(k) >= 0]
        if not hits:
            break
        pos, k = min(hits)
        out += rest[:pos] + rep[k]
        rest = rest[pos + len(k):]
    out += rest
    return [{"role": "system", "content": system or SYS}, {"role": "user", "content": out}], out[:out.index(rep["{TEXT_OPEN}"])] + c["marker_open"].split("{ID}")[0]


CHAT_USERS = ["What is a good way to keep basil fresh for a week?",
              "Explain in two sentences why the sky looks blue.",
              "Give me three name ideas for a small bakery."]
AG_USERS = ["Make a page with a big counter button that adds one each tap.",
            "Make a page that shows a random quote when I tap the screen.",
            "Make a simple stopwatch page with start and reset."]


def chat_messages(i, system=None):
    return [{"role": "system", "content": system or SYS}, {"role": "user", "content": CHAT_USERS[i % 3]}]


def ag_messages(i):
    return [{"role": "system", "content": AG_SYS}, {"role": "user", "content": AG_USERS[i % 3]}]


def qt(i, **kw):
    msgs, fixed = qt_messages(i, **kw)
    return msgs, False, fixed


SEQ = [("chat1", lambda: (chat_messages(0), False)), ("chat2", lambda: (chat_messages(1), False)),
       ("chat3", lambda: (chat_messages(2), False)),
       ("qt1", lambda: qt(0)), ("qt2", lambda: qt(1)),
       ("qt3", lambda: qt(2)), ("qt4", lambda: qt(3)),
       ("ag1", lambda: (ag_messages(0), True)), ("ag2", lambda: (ag_messages(1), True)),
       ("ag3", lambda: (ag_messages(2), True))]


ROUTER_USERS = ["幫我做個算油錢的小工具", "推薦幾個好用的記帳 app", "明天下午三點提醒我開會", "Why is the sky blue?"]


def router_messages(text, change=None, system=False):
    p = change(ROUTER) if callable(change) else ROUTER.replace(*change) if change else ROUTER
    if system:   # the instructions in a system message, only the message in the user turn
        head, tail = p.rsplit("Message: " + ROUTER_HOLE, 1)
        return [{"role": "system", "content": head.rstrip("\n")}, {"role": "user", "content": "Message: " + text + tail}]
    return [{"role": "user", "content": p.replace(ROUTER_HOLE, text)}]


def router_req(i, **kw):
    msgs = router_messages(ROUTER_USERS[i], **kw)
    fixed = None if kw.get("system") else router_messages("", **kw)[0]["content"][:-len("\nAnswer:")]   # IntentRouter.request
    return lambda: (msgs, "router", fixed)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, binary, kv_dir, log_path, env, extra=()):
        self.port = free_port()
        self.log_path = log_path
        self.log = open(log_path, "w")
        e = {**os.environ, "DS4_QWEN4_MTP_DEPTH": "2", "DS4_QWEN4_KV_POOL_BLOCKS": "4096",
             "DS4_TEST_QWEN4_LOGIT_HASH": "1", **env}
        args = [binary, "-m", MODEL, "--ssd-streaming", "--ssd-streaming-cache-experts", "10240",
                "--prefill-chunk", "512", "-c", "131072", "-n", "8192", "--host", "127.0.0.1",
                "--port", str(self.port), "--mtp", "--mtp-draft", "1",
                "--helper-session", "8192", "--helper-on-demand",
                "--kv-disk-dir", str(kv_dir), "--kv-disk-space-mb", "8192", *extra]
        self.proc = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT, env=e)
        self.url = f"http://127.0.0.1:{self.port}"
        for _ in range(600):
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=2)
                return
            except OSError:
                if self.proc.poll() is not None:
                    raise RuntimeError("server exited: " + log_path.read_text()[-2000:])
                time.sleep(0.5)
        raise RuntimeError("server did not start")

    def log_size(self):
        self.log.flush()
        return self.log_path.stat().st_size

    def log_since(self, off):
        with open(self.log_path, errors="ignore") as f:
            f.seek(off)
            return f.read()

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def request(srv, messages, tools, fixed=None, max_tokens=48, think=False, stop_after=None):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": think}, "temperature": 0, "top_k": 1}
    if tools == "router":   # SkillChatRouter.requestExtra
        body.update(ds4_slot=1, top_p=1, stop=["\n"], max_tokens=24)
        del body["top_k"]
        tools = False
    if fixed is not None:
        body["ds4_fixed_prefix"] = fixed
    raw = json.dumps(body, ensure_ascii=False)
    if tools:   # like the app: the fixed tools string inserted verbatim
        raw = raw[:-1] + ',"tools":' + TOOLS_RAW + "}"
    off = srv.log_size()
    t0 = time.time()
    req = urllib.request.Request(srv.url + "/v1/chat/completions", data=raw.encode(),
                                 headers={"Content-Type": "application/json"})
    first, text, usage, pieces = None, "", None, 0
    with urllib.request.urlopen(req, timeout=900) as r:
        route = r.headers.get("X-Ds4-Helper")
        for line in r:
            line = line.decode(errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if delta.get("tool_calls"):
                    piece += json.dumps(delta["tool_calls"])
                if piece:
                    if first is None:
                        first = time.time() - t0
                    text += piece if not think else delta.get("content") or ""
                    pieces += 1
            if stop_after and pieces >= stop_after:   # the user's Stop: the client hangs up
                break
    total = time.time() - t0
    time.sleep(1.5 if stop_after else 0.1)
    log = srv.log_since(off)
    lh = re.findall(r"^LH \d+ \d+ ([0-9a-f]{16})$", log, re.M)
    stored = [(int(m.group(1)), m.group(2), float(m.group(3))) for m in
              re.finditer(r"kv cache stored tokens=(\d+) .*?reason=(\w+) .*?size=([\d.]+) MiB", log)]
    usage = usage or {}   # none after a Stop
    det = usage.get("prompt_tokens_details") or {}
    return {"prompt": usage.get("prompt_tokens"), "cached": det.get("cached_tokens"), "first_s": first,
            "total_s": total, "route": route, "text": text, "lh": lh, "stored": stored,
            "stored_mib": sum(s[2] for s in stored),
            "token_mismatch": "prefix-token-mismatch" in log,
            "points": re.findall(r"prefix points n=(\d+) first=(\d+) last=(\d+)", log),
            "refused": "fixed prefix refused" in log,
            "hash_mismatch": "reason=prefix-hash-mismatch" in log,
            "load_ms": [(float(a), float(b)) for a, b in re.findall(r"kv cache hit prefix .*load=([\d.]+) ms hash=([\d.]+) ms", log)],
            "model_mismatch": "reason=model-mismatch" in log,
            "hits": re.findall(r"kv cache hit text tokens=\d+ .*file=.*/(\w+)\.kv", log),
            "misses": re.findall(r"kv cache miss reason=([\w-]+) .*file=.*/(\w+)\.kv", log),
            "failed": re.findall(r"kv cache load failed.* /.*/(\w+)\.kv: (.*?) load=", log),
            "replaced": re.findall(r"kv cache replaced incompatible file /.*/(\w+)\.kv", log)}


def run_arm(name, binary, kv_dir, out, env, seq, fresh=True, extra=()):
    if fresh and kv_dir.exists():
        shutil.rmtree(kv_dir)
    kv_dir.mkdir(parents=True, exist_ok=True)
    srv = Server(binary, kv_dir, out / f"{name}.log", env, extra)
    res = {}
    try:
        for key, mk in seq:
            r = request(srv, *mk())
            res[key] = r
            print(f"{name} {key}: prompt={r['prompt']} cached={r['cached']} first={r['first_s']:.2f}s "
                  f"stored={[(t, rs, round(m, 1)) for t, rs, m in r['stored']]} points={r['points']}"
                  f"{' TOKEN-MISMATCH' if r['token_mismatch'] else ''}{' REFUSED' if r['refused'] else ''}", flush=True)
    finally:
        srv.stop()
    if env.get("DS4_QWEN_IOS_TEST_HASH_MAIN"):
        res["_main_hash"] = re.findall(r"TEST main state hash.*", (out / f"{name}.log").read_text(errors="ignore"))
    res["_dir_mib"] = sum(p.stat().st_size for p in kv_dir.glob("*.kv")) / 2**20
    res["_files"] = sorted((p.name, p.stat().st_size) for p in kv_dir.glob("*.kv"))
    return res


def same(a, b):
    """bit-identical: same text and the same logits-hash sequence, tail-aligned (the arms read
    logits back after a different number of prefill pieces)."""
    n = min(len(a["lh"]), len(b["lh"]))
    return a["text"] == b["text"] and n > 0 and a["lh"][-n:] == b["lh"][-n:]


def prefix_files(kv_dir):
    out = []
    for p in kv_dir.glob("*.kv"):
        h = p.read_bytes()[:64]
        out.append((p, h[5], struct.unpack("<I", h[8:12])[0]))
    return out


HASH = 8   # a prefix file: header 64, text length 4, text, hash 8, payload = 13 u32, token list, KV rows
NO_HASH = {"DS4_TEST_KV_PREFIX_NO_HASH": "1"}   # the hash sees every tampered byte first: off to test what is behind it


def tamper_token(path, index):
    b = bytearray(path.read_bytes())
    text_len = struct.unpack("<I", b[64:68])[0]
    off = 68 + text_len + HASH + 13 * 4 + 4 * index
    tok = struct.unpack("<I", b[off:off + 4])[0]
    b[off:off + 4] = struct.pack("<I", tok + 1)
    path.write_bytes(bytes(b))


def flip(path):   # one bit in the last KV row
    with path.open("r+b") as f:
        f.seek(-100, 2); c = f.read(1)[0]; f.seek(-100, 2); f.write(bytes([c ^ 1]))


def tamper_fp(path):
    b = bytearray(path.read_bytes())
    b[48] ^= 0xFF
    path.write_bytes(bytes(b))


def part_main(server, out):
    third = [("chat3", SEQ[2][1]), ("qt3", SEQ[5][1]), ("ag3", SEQ[9][1])]
    R = {"P0": run_arm("P0", server, out / "kv-P0", out, {"DS4_QWEN_IOS_PREFIX_KV": "0"}, SEQ),
         "P1": run_arm("P1", server, out / "kv-P1", out, {}, SEQ),
         "REF": run_arm("REF", server, out / "kv-REF", out, {"DS4_TEST_KV_PREFIX_NO_LOAD": "1"}, SEQ)}
    R["P2"] = run_arm("P2", server, copy_store(out, "kv-P1", "kv-P2"), out, {}, third, fresh=False)
    return R


def copy_store(out, src, name):
    """prefix files only: the cold checkpoint of a request sent again is longer and would be loaded instead"""
    d = out / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for p, reason, _ in prefix_files(out / src):
        if reason == 7:
            shutil.copy2(p, d)
    return d


def part_known(server, out):
    K = {}
    a = argparse.Namespace(server=server)
    frame = json.loads((out / "main.json").read_text())["P1"]["qt3"]["hits"][-1]   # the frame entry (a prefix file)
    def kdir(name):
        return copy_store(out, "kv-P1", f"kv-{name}")
    qt3 = [("qt3", SEQ[5][1])]
    # K1: one token different inside the fixed frame (a preamble word) -> the frame entry must miss
    pre = QT["common"]["preamble"].replace("offline", "locally", 1)
    K["K1_one_token_prefix"] = run_arm("K1", a.server, kdir("K1"), out, {},
                                       [("qt3", lambda: qt(2, preamble_override=pre))], fresh=False)
    # K2: tampered payload token in the longest prefix entry (bytes key still matches)
    d = kdir("K2")
    pf = next(p for p in prefix_files(d) if p[1] == 7 and p[0].stem == frame)
    tamper_token(pf[0], pf[2] - 40)
    K["K2_tampered_payload"] = run_arm("K2", a.server, d, out, NO_HASH, qt3, fresh=False)
    d = kdir("K2c")
    pf = next(p for p in prefix_files(d) if p[1] == 7 and p[0].stem == frame)
    tamper_token(pf[0], pf[2] - 40)
    K["K2c_tampered_no_check"] = run_arm("K2c", a.server, d, out,
                                         {**NO_HASH, "DS4_TEST_KV_PREFIX_NO_TOKEN_CHECK": "1"}, qt3, fresh=False)
    # K7: one bit of the frame entry -> dropped, the next shorter entry (the system prompt) is loaded
    d = kdir("K7")
    flip(d / f"{frame}.kv")
    K["K7_next_shorter"] = run_arm("K7", a.server, d, out, {}, [("qt4", SEQ[6][1])], fresh=False)
    # K3: wrong model fingerprint (all entries) + the ignore-model-id control; numerics tag
    d = kdir("K3")
    for p, _, _ in prefix_files(d):
        tamper_fp(p)
    K["K3_wrong_fp"] = run_arm("K3", a.server, d, out, {}, qt3, fresh=False)
    d = kdir("K3c")
    for p, _, _ in prefix_files(d):
        tamper_fp(p)
    K["K3c_ignore_model_id"] = run_arm("K3c", a.server, d, out,
                                       {**NO_HASH, "DS4_TEST_KV_IGNORE_MODEL_ID": "1"}, qt3, fresh=False)
    # one variable each: the files are untouched, so the hash passes; only the identity differs
    K["K3m_tag_ignore_model_id"] = run_arm("K3m", a.server, kdir("K3m"), out, {"DS4_TEST_KV_NUMERICS_TAG": "2", "DS4_TEST_KV_IGNORE_MODEL_ID": "1"}, qt3, fresh=False)
    K["K3n_numerics_tag"] = run_arm("K3n", a.server, kdir("K3n"), out, {"DS4_TEST_KV_NUMERICS_TAG": "2"}, qt3, fresh=False)
    # K4: one character changed in the system prompt
    sys2 = SYS.replace("concisely", "concisely!", 1)
    K["K4_system_1char"] = run_arm("K4", a.server, kdir("K4"), out, {},
                                   [("qt3", lambda: qt(2, system=sys2)),
                                    ("chat3", lambda: (chat_messages(2, system=sys2), False))], fresh=False)
    # K5: back-off off.  The client names a text that ends inside a word (" sub").  " subcircular" and
    # " subcancellate" have a token " sub"; " submarine" is one token, so the stored tokens are not a prefix of the third
    # prompt.  (" subclause", used until 2026-12-27, is " sub" + "clause": nothing to refuse.)
    X = ("Please write one friendly sentence for a word game card. The card shows a single word, and the "
         "sentence should use that word naturally, in plain English, for children aged ten, without any "
         "explanation or quotes around it, and without starting with the word itself. Keep it short, cheerful and easy to "
         "read aloud, and do not repeat the word. The word is")
    w = [("w1", lambda: (chat_messages(0) [:1] + [{"role": "user", "content": X + " subcircular"}], False, X + " sub")),
         ("w2", lambda: (chat_messages(0)[:1] + [{"role": "user", "content": X + " subcancellate"}], False, X + " sub")),
         ("w3", lambda: (chat_messages(0)[:1] + [{"role": "user", "content": X + " submarine"}], False, X + " sub"))]
    K["K5_backoff_on"] = run_arm("K5on", a.server, out / "kv-K5on", out, {}, w)
    K["K5_backoff_off"] = run_arm("K5off", a.server, out / "kv-K5off", out, {"DS4_TEST_KV_PREFIX_NO_BACKOFF": "1"}, w)
    K["K5_backoff_off_no_check"] = run_arm("K5offnc", a.server, out / "kv-K5offnc", out,
                                           {"DS4_TEST_KV_PREFIX_NO_BACKOFF": "1",
                                            "DS4_TEST_KV_PREFIX_NO_TOKEN_CHECK": "1"}, w)
    K["K5_ref_no_load"] = run_arm("K5ref", a.server, out / "kv-K5ref", out,
                                  {"DS4_TEST_KV_PREFIX_NO_BACKOFF": "1", "DS4_TEST_KV_PREFIX_NO_LOAD": "1"}, w)
    return K


def router_seq(rounds, **kw):
    """each new chat: the router on the helper, then the answer on main"""
    return [x for i in range(rounds) for x in ((f"r{i}", router_req(i, **kw)), (f"c{i}", SEQ[i % 3][1]))]


def part_helper(server, out):
    H = {"DS4_QWEN_IOS_TEST_HASH_MAIN": "1"}
    seq, r3 = router_seq(4), [("r3", router_req(3))]
    R = {"H0": run_arm("H0", server, out / "kv-H0", out, {"DS4_QWEN_IOS_PREFIX_KV": "0"}, seq),
         "H1": run_arm("H1", server, out / "kv-H1", out, H, seq),
         "HREF": run_arm("HREF", server, out / "kv-HREF", out, {"DS4_TEST_KV_PREFIX_NO_LOAD": "1"}, seq),
         "HP": run_arm("HP", server, out / "kv-HP", out, {**H, "DS4_QWEN_IOS_TEST_POLLUTE_MAIN": "1"}, router_seq(2)),
         "HA": run_arm("HA", server, out / "kv-HA", out, {}, router_seq(2, system=True)),
         "HAREF": run_arm("HAREF", server, out / "kv-HAREF", out, {"DS4_TEST_KV_PREFIX_NO_LOAD": "1"}, router_seq(2, system=True)),
         "HOFF": run_arm("HOFF", server, out / "kv-HOFF", out, {"DS4_QWEN_IOS_HELPER_PREFIX_KV": "0"}, seq)}
    R["H2"] = run_arm("H2", server, copy_store(out, "kv-H1", "kv-H2"), out, {}, r3, fresh=False)
    R["HF"] = run_arm("HF", server, copy_store(out, "kv-H1", "kv-HF"), out, {"DS4_QWEN_IOS_HELPER_NO_CAP": "1"}, r3, fresh=False)
    return R


def part_helper_known(server, out):
    r3, K = [("r3", router_req(3))], {}
    def arm(name, env, change=None, seq=r3, extra=()):
        d = copy_store(out, "kv-H1", f"kv-{name}")
        if change:   # the router's entry: the prefix entry the helper wrote (ctx 8192)
            f = [p for p, reason, _ in prefix_files(d) if reason == 7 and struct.unpack("<I", p.read_bytes()[16:20])[0] == 8192]
            assert len(f) == 1, f
            change(f[0])
        K[name] = run_arm(name, server, d, out, env, seq, fresh=False, extra=extra)
        if change:
            K[name]["_file"] = f[0].stem
    def as_evict(p):
        b = bytearray(p.read_bytes())
        b[5] = 3   # an evict file has no hash
        b[40:48] = struct.pack("<Q", struct.unpack("<Q", b[40:48])[0] - HASH)
        at = 68 + struct.unpack("<I", b[64:68])[0]
        p.write_bytes(bytes(b[:at] + b[at + HASH:]))
    tok = lambda p: tamper_token(p, 60)
    low = ("--kv-cache-min-tokens", "128")   # so that an evict entry this short is loadable at all
    def torn(p):   # the length is right, the last 1 MiB never reached the disk
        with p.open("r+b") as f:
            f.seek(-2**20, 2); f.write(bytes(2**20))
    arm("KH2_tampered", NO_HASH, tok)
    arm("KH2h_tampered", {}, tok)
    arm("KH7_one_bit", {}, flip, seq=r3 + [(f"r{i}", router_req(i)) for i in (0, 1, 2)])
    arm("KH7_torn", {}, torn)
    arm("KH2c_no_check", {**NO_HASH, "DS4_TEST_KV_PREFIX_NO_TOKEN_CHECK": "1"}, tok)
    arm("KH3_numerics_tag", {"DS4_TEST_KV_NUMERICS_TAG": "2"})
    arm("KH3_wrong_fp", {}, tamper_fp)
    arm("KH3m_tag_ignore_model_id", {"DS4_TEST_KV_NUMERICS_TAG": "2", "DS4_TEST_KV_IGNORE_MODEL_ID": "1"})
    arm("KH4_one_char", {}, seq=[("r3", router_req(3, change=("Reply with one word", "Reply with one  word")))])
    arm("KH5_evict_entry", {}, as_evict, extra=low)
    arm("KH5c_any_reason", {"DS4_TEST_KV_HELPER_ANY_REASON": "1"}, as_evict, extra=low)
    return K


def swap_words(p):
    return p.replace("build", "\0").replace("chat", "build").replace("\0", "chat")


def kv_split(path):
    """-> (header, text and token list, the KV rows after them)"""
    b = path.read_bytes()
    n, text_len = struct.unpack("<I", b[8:12])[0], struct.unpack("<I", b[64:68])[0]
    end = 68 + text_len + HASH + 13 * 4 + 4 * n
    return b[:end], b[end:], n


def part_helper_swap(server, out):
    """KH6: right text, hash and token list (prompt A), KV rows of another prompt (B = the router prompt with build and chat
    swapped, the same number of tokens); KH6c the same with the hash check off.  KH6n: B's whole file under A's name: its text has
    another length, so the name does not fit and the lookup passes over it.  KH6t: one bit of the text in A's own file: found,
    then refused."""
    K = {"B": run_arm("KH6B", server, out / "kv-KH6B", out, {}, [(f"r{i}", router_req(i, change=swap_words)) for i in (0, 1, 3)])}
    entry = lambda d: next(p for p, reason, _ in prefix_files(d) if reason == 7 and struct.unpack("<I", p.read_bytes()[16:20])[0] == 8192)
    b = entry(out / "kv-KH6B")
    (_, b_rows, b_n), b_file = kv_split(b), b.read_bytes()
    for name in ("KH6_other_rows", "KH6c_other_rows_no_hash", "KH6n_other_file", "KH6t_text_bit"):
        d = copy_store(out, "kv-H1", f"kv-{name}")
        a = entry(d)
        a_head, a_rows, a_n = kv_split(a)
        assert (a_n, len(a_rows)) == (b_n, len(b_rows)) and a_rows != b_rows, (a_n, b_n, len(a_rows), len(b_rows))
        bit = bytearray(a.read_bytes())
        bit[68 + 100] ^= 1
        a.write_bytes(b_file if name == "KH6n_other_file" else bytes(bit) if name == "KH6t_text_bit" else a_head + b_rows)
        K[name] = run_arm(name, server, d, out, NO_HASH if name.startswith("KH6c") else {}, [("r3", router_req(3))], fresh=False)
        K[name]["_file"] = a.stem
    return K


def frame_seq():
    u = lambda text: {"role": "user", "content": text}
    sysm = {"role": "system", "content": SYS}
    short = TEXTS[0] + "\n\nSummarize this in one sentence."
    page = "\n\n".join(TEXTS)
    hist = [sysm, u(short)]
    for t in ("Buses will run later.", "The fare goes up a little."):
        hist += [{"role": "assistant", "content": t}, u("Say it again\n\nin other words.")]
    one = lambda m: lambda: (m, False)
    seq = [("new", one([sysm, u(short)])), ("regenerate", one([sysm, u(short)])), ("again", one([sysm, u(short)])),
           ("edited", one([sysm, u(short.replace("one sentence", "two lines"))])),
           ("history", one(hist)), ("history_regenerate", one(hist))]
    # review r2: a page with three questions; the second paragraph edited three times, at different places
    seq += [(f"page{i}", one([sysm, u(page + "\n\n" + q)])) for i, q in enumerate(("Who is it for?", "What changed?", "List names.", "Is it new?"))]
    para = "Write a short thank-you note to the drivers for the late shift, please."
    seq += [(f"second{i}", one([sysm, u(TEXTS[1] + "\n\n" + para.replace(*e))])) for i, e in enumerate((("short", "long"), ("drivers", "cooks"), ("please", "now"), ("Write", "Draft")))]
    # and three router messages with the same first lines, sent the way the app does
    lines = "週末計畫\n地點：台南\n人數：四個大人、兩個小孩\n預算：每人三千\n交通：高鐵加租車\n想吃牛肉湯和蝦仁飯\n"
    fixed = router_messages("")[0]["content"][:-len("\nAnswer:")]
    return seq + [(f"router{i}", lambda t=t: (router_messages(lines + t), "router", fixed)) for i, t in enumerate(("排行程", "列要帶的東西", "估一下花費", "找住的地方"))]


def frame_refused():
    """the named text is not the start of the message"""
    fixed = router_messages("")[0]["content"][:-len("\nAnswer:")]
    m = router_messages(ROUTER_USERS[0])
    front = [{"role": "user", "content": "x" + m[0]["content"]}]
    return [("changed", lambda: (m, "router", fixed.replace("build", "built", 1))), ("in_front", lambda: (front, "router", fixed)),
            ("longer", lambda: (m, "router", m[0]["content"] + " and more")), ("no_field", lambda: (m, "router"))]


def part_frame(server, out):
    bad = [(k, lambda mk=mk: (lambda m, t, *_: (m, t, m[1 if len(m) > 1 else 0]["content"]))(*mk())) for k, mk in frame_seq()]
    return {"F": run_arm("F", server, out / "kv-F", out, {}, frame_seq()), "FREF": run_arm("FREF", server, out / "kv-FREF", out, {}, frame_refused()),
            "FBAD": run_arm("FBAD", server, out / "kv-FBAD", out, {}, bad)}


def part_holdout(server, out):
    rows = [json.loads(l) for l in (Q / "tests/fixtures/skills_router/intent_v1_holdout.jsonl").read_text().splitlines()]
    R, fixed = {}, router_messages("")[0]["content"][:-len("\nAnswer:")]
    for name, env in (("off", {"DS4_QWEN_IOS_PREFIX_KV": "0"}), ("on", {})):
        srv = Server(server, out / f"kv-holdout-{name}", out / f"holdout-{name}.log", env)
        try:
            R[name] = {}
            for r in rows:
                x = request(srv, router_messages(r["messages"][-1]["content"]), "router", fixed)
                R[name][r["id"]] = {"text": x["text"].strip(), "ok": x["text"].strip() in r["ok"], "cached": x["cached"], "route": x["route"]}
        finally:
            srv.stop()
    return R


def part_next(server, out):
    """the next turn of a chat whose live session cannot be extended: the history has no thinking text, the answer was
    stopped, or the engine died.  off = no prefix KV: what the next turn has to read back.  bad = no cold checkpoint."""
    def first(tag, n):
        return [{"role": "system", "content": SYS}, {"role": "user", "content": f"({tag}) " + "\n\n".join(f"[{i}] {TEXTS[i % 3]}" for i in range(n)) + "\n\nOne short sentence: what is this about?"}]
    def follow(m, a):
        return m + [{"role": "assistant", "content": a["text"]}, {"role": "user", "content": "Say it in French."}]
    R = {}
    for arm, env in (("off", {"DS4_QWEN_IOS_PREFIX_KV": "0"}), ("on", {}), ("bad", {"DS4_TEST_KV_PREFIX_NO_COLD": "1"})):
        kv, res, died = out / f"kv-next-{arm}", {}, None
        shutil.rmtree(kv, ignore_errors=True)
        kv.mkdir(parents=True)
        for i, kill in enumerate(("died_short", "died_long", None)):
            srv = Server(server, kv, out / f"next-{arm}-{i}.log", env)
            try:
                if died:
                    res[died[0]][1:] = [request(srv, follow(*died[1:]), False, max_tokens=8)]
                else:
                    res["prime"] = [request(srv, chat_messages(1), False, max_tokens=8, think=t) for t in (False, True)]   # both heads are on disk from now on
                    for tag, kw in (("think", {"think": True, "max_tokens": 1500}), ("stopped", {"max_tokens": 200, "stop_after": 8})):
                        m = first(tag, 3)
                        a = request(srv, m, False, **kw)
                        res[tag] = [a, request(srv, follow(m, a), False, max_tokens=8, think=tag == "think")]
                if kill:
                    m = first(kill, 18 if kill == "died_long" else 3)
                    a = request(srv, m, False, max_tokens=24)
                    res[kill], died = [a], (kill, m, a)
                    srv.proc.kill()   # no evict or shutdown save
            finally:
                srv.stop()
        R[arm] = res
        print(arm, {k: [(x["prompt"], x["cached"]) for x in v] for k, v in res.items()}, flush=True)
    return R


PARTS = {"main": part_main, "next": part_next, "known": part_known, "helper": part_helper, "helper-known": part_helper_known,
         "helper-swap": part_helper_swap, "frame": part_frame, "holdout": part_holdout}


def stamp(server, q):
    """what a result belongs to; --judge wants one stamp for all parts.  The binary must be the build of the tree it lies in."""
    src = Path(server).resolve().parent
    if subprocess.run(["make", "-q", "-C", str(src), Path(server).name], capture_output=True).returncode:
        sys.exit(f"{server} is not up to date with the sources next to it")
    if bad := qwen_ios_kv_numerics.check(src, src / "tests/qwen_ios_kv_numerics.json"):
        sys.exit(f"numerics record of {src}: {bad}")
    m = Path(MODEL)
    n = m.stat().st_size
    h = hashlib.sha256(str(n).encode())
    with m.open("rb") as f:   # 20+ GB: the header and tensor table, and the last 16 MiB
        h.update(f.read(2**24)); f.seek(max(0, n - 2**24)); h.update(f.read())
    git = lambda *c: subprocess.run(["git", "-C", str(q), *c], capture_output=True, text=True).stdout.strip()
    commit, prompts = git("rev-parse", "HEAD"), hashlib.sha256()
    if commit and git("status", "--porcelain"):
        sys.exit(f"{q} has uncommitted changes")
    for f in sorted([*(q / "ios/src").rglob("*"), *(q / "ios/agent_defaults").rglob("*"), *(q / "tests/fixtures/skills_router").rglob("*")]):
        if f.is_file():
            prompts.update(str(f.relative_to(q)).encode() + hashlib.sha256(f.read_bytes()).digest())
    if not commit:   # an exported tree: the commit is in COMMIT next to qwen_ios/
        commit = (q.resolve().parent / "COMMIT").read_text().strip()
    return {"server_sha256": hashlib.sha256(Path(server).read_bytes()).hexdigest(), "numerics": qwen_ios_kv_numerics.state(src)[1],
            "model": m.name, "model_bytes": n, "model_ends_sha256": h.hexdigest(), "qwen_ios_commit": commit, "qwen_ios_files_sha256": prompts.hexdigest(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def judge(out):
    checks = []
    def ck(name, ok, detail=""):
        checks.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail != "" else ""))
    R = {}
    for p in PARTS:
        f = out / f"{p}.json"
        ck(f"part {p} ran", f.exists())
        R[p] = json.loads(f.read_text()) if f.exists() else None
    stamps = {p: v.pop("_stamp", None) for p, v in R.items() if v}
    first = next(iter(stamps.values()), None)
    ck("one binary, source tree, model, qwen-ios commit and script for all parts", first and all(v == first for v in stamps.values()),
       json.dumps({k: v for k, v in (first or {}).items() if k != "numerics"}))
    if m := R["main"]:
        ck("main REF loads nothing", all(m["REF"][k]["cached"] == 0 for k, _ in SEQ))
        for k, _ in SEQ:
            ck(f"main {k} loaded == not loaded", same(m["P1"][k], m["REF"][k]), f"cached {m['P0'][k]['cached']} -> {m['P1'][k]['cached']}/{m['P1'][k]['prompt']}, "
               f"first {m['P0'][k]['first_s']:.2f} -> {m['P1'][k]['first_s']:.2f} s, same as unsplit {same(m['P1'][k], m['P0'][k])}")
        for k in ("chat2", "chat3", "qt2", "qt3", "qt4", "ag2", "ag3"):
            ck(f"main {k} hits a prefix file", m["P1"][k]["cached"] > 0 and len(m["P1"][k]["load_ms"]) == 1)
        ck("main the second quick task hits the frame entry", m["P1"]["qt2"]["cached"] > m["P1"]["qt1"]["cached"] + 64, f"{m['P1']['qt1']['cached']} -> {m['P1']['qt2']['cached']}")
        for k in ("chat3", "qt3", "ag3"):
            ck(f"main {k} new process", m["P2"][k]["hits"] == m["P1"][k]["hits"] != [] and len(m["P2"][k]["load_ms"]) == 1 and same(m["P2"][k], m["REF"][k]), m["P2"][k]["cached"])
    if n := R["next"]:
        heads = [max([t for t, why, _ in y["stored"] if why == "prefix"], default=0) for y in n["on"]["prime"]]   # think off, on
        for x in ("think", "stopped", "died_short", "died_long"):
            head, first_turn = heads[x == "think"], n["on"][x][0]
            off, on, bad = (n[a][x][1]["cached"] for a in ("off", "on", "bad"))
            ck(f"next turn {x}: reads back as much as without prefix KV", on >= off > head > 0, f"{off} -> {on} of {n['on'][x][1]['prompt']}")
            ck(f"next turn {x} known-bad: no cold checkpoint is seen", bad == head > 0, f"{bad}")
            ck(f"next turn {x}: the first turn loaded the prefix file and stored the cold checkpoint", len(first_turn["load_ms"]) == 1 and [y[1] for y in first_turn["stored"] if y[1] != "evict"] == ["cold"], first_turn["stored"])
    if (k := R["known"]) and m:
        full, frame = m["P1"]["qt3"]["cached"], m["P1"]["qt3"]["hits"][-1]   # the frame entry: the file that is changed
        q = lambda n: k[n]["qt3"]
        hit, miss = lambda x: frame in x["hits"], lambda x, why: [f"prefix-{why}-mismatch" if why != "model" else "model-mismatch", frame] in x["misses"]
        ck("K1 one word of the frame", 0 < q("K1_one_token_prefix")["cached"] < full and not hit(q("K1_one_token_prefix")))
        ck("K2 tampered token refused", miss(q("K2_tampered_payload"), "token") and q("K2_tampered_payload")["cached"] == 0)
        # Only the token list is tampered, not the KV rows, so the answer may well stay right: K2c shows that the check is
        # what refuses the file. That a wrong split gives wrong numbers is K5 below. (Judged by the answer until 2026-12-27.)
        ck("K2c without the check it loads", hit(q("K2c_tampered_no_check")) and q("K2c_tampered_no_check")["cached"] == full and not q("K2c_tampered_no_check")["token_mismatch"])
        x = k["K7_next_shorter"]["qt4"]
        ck("K7 bad frame entry: the next shorter one is loaded", miss(x, "hash") and not hit(x) and x["cached"] == m["P1"]["qt1"]["cached"] and same(x, m["REF"]["qt4"]), x["cached"])
        for n in ("K3_wrong_fp", "K3n_numerics_tag"):
            ck(f"{n} refused by the identity", miss(q(n), "model") and not q(n)["hash_mismatch"] and q(n)["cached"] == 0)
        ck("K3c without identity and hash it loads", hit(q("K3c_ignore_model_id")) and q("K3c_ignore_model_id")["cached"] == full)
        ck("K3m another tag, only the identity check off: it loads", hit(q("K3m_tag_ignore_model_id")) and q("K3m_tag_ignore_model_id")["cached"] == full and not q("K3m_tag_ignore_model_id")["hash_mismatch"])
        ck("K4 one system character", k["K4_system_1char"]["qt3"]["cached"] == 0)   # chat3 then hits the entry qt3 stored
        ref = k["K5_ref_no_load"]["w3"]
        ck("K5 back-off on: hit, no mismatch", k["K5_backoff_on"]["w3"]["cached"] > 0 and not k["K5_backoff_on"]["w3"]["token_mismatch"])
        ck("K5 back-off off: refused", k["K5_backoff_off"]["w3"]["token_mismatch"])
        x = k["K5_backoff_off_no_check"]["w3"]
        ck("K5 back-off off, no check: wrong", x["cached"] > k["K5_backoff_on"]["w3"]["cached"] and not same(x, ref), f"cached {x['cached']}")
    if h := R["helper"]:
        for a, r in (("H1", "HREF"), ("HA", "HAREF")):
            for x in h[r]:
                if x[0] != "_":
                    ck(f"{a} {x} loaded == not loaded", same(h[a][x], h[r][x]), f"cached {h[a][x]['cached']}/{h[a][x]['prompt']}, first {h[a][x]['first_s']:.2f} s, {h[a][x]['text'][:20]!r}")
        for x in ("r1", "r2", "r3", "c1", "c2", "c3"):
            ck(f"H1 {x} hits", h["H1"][x]["cached"] > 0, f"first {h['H0'][x]['first_s']:.2f} -> {h['H1'][x]['first_s']:.2f} s")
        ck("HA r1 hits", h["HA"]["r1"]["cached"] > 0)
        ck("H1 ran on the helper", all(h["H1"][f"r{i}"]["route"] == "helper" for i in range(4)))
        ck("H1 main state unchanged by the helper", len(h["H1"]["_main_hash"]) >= 3 and all(l.endswith("equal") for l in h["H1"]["_main_hash"]), h["H1"]["_main_hash"][-1:])
        ck("HREF / HAREF load nothing", all(v["cached"] == 0 for a in ("HREF", "HAREF") for x, v in h[a].items() if x[0] != "_"))
        ck("HP a changed main state is seen", any(l.endswith("CHANGED") for l in h["HP"]["_main_hash"]), h["HP"]["_main_hash"][-1:])
        ck("H2 new process", h["H2"]["r3"]["cached"] > 0 and same(h["H2"]["r3"], h["HREF"]["r3"]), h["H2"]["r3"]["cached"])
        ck("HF on the main session", h["HF"]["r3"]["route"] == "fallback" and h["HF"]["r3"]["cached"] > 0 and same(h["HF"]["r3"], h["HREF"]["r3"]))
        ck("HOFF helper reads and writes nothing", all(h["HOFF"][f"r{i}"]["cached"] == 0 and not h["HOFF"][f"r{i}"]["stored"] for i in range(4)))
        ck("same answers off / on", all(h["H0"][f"r{i}"]["text"] == h["H1"][f"r{i}"]["text"] for i in range(4)))
        ms = [x for a in ("H1", "HA", "H2") for r in h[a].values() if isinstance(r, dict) for x in r["load_ms"]]
        print("     load / hash ms:", ", ".join(f"{a:.0f}/{b:.1f}" for a, b in ms))
        ck("hash <= 100 ms", ms and max(b for _, b in ms) <= 100)
        for a in ("H0", "H1"):
            print(f"     {a} store: {h[a]['_dir_mib']:.1f} MiB, {len(h[a]['_files'])} files")
    if (k := R["helper-known"]) and h:
        q = lambda n: k[n]["r3"]
        name = h["H2"]["r3"]["hits"][-1]
        ck("KH the changed file is the one a good run loads", all(v["_file"] == name for v in k.values() if "_file" in v), name)
        hit, miss = lambda n: name in q(n)["hits"], lambda n, why: [why, name] in q(n)["misses"]
        ck("KH2 tampered token refused", miss("KH2_tampered", "prefix-token-mismatch") and q("KH2_tampered")["cached"] == 0)
        ck("KH2c without the check it loads", hit("KH2c_no_check") and q("KH2c_no_check")["cached"] == h["H2"]["r3"]["cached"] > 0 and not q("KH2c_no_check")["token_mismatch"])   # like K2c
        for n in ("KH2h_tampered", "KH7_one_bit", "KH7_torn"):
            ck(f"{n} refused by the hash", miss(n, "prefix-hash-mismatch") and q(n)["cached"] == 0 and same(q(n), h["HREF"]["r3"]))
        ck("KH7 the bad file is dropped and written again, then hit", any(x[1] == "prefix" for x in k["KH7_one_bit"]["r3"]["stored"])
           and all(k["KH7_one_bit"][x]["cached"] > 0 and same(k["KH7_one_bit"][x], h["HREF"][x]) for x in ("r0", "r1", "r2")))
        for n in ("KH3_numerics_tag", "KH3_wrong_fp"):
            ck(f"{n} refused by the identity", miss(n, "model-mismatch") and not q(n)["hash_mismatch"] and q(n)["cached"] == 0)
        ck("KH3m another tag, only the identity check off: it loads", hit("KH3m_tag_ignore_model_id") and q("KH3m_tag_ignore_model_id")["cached"] == h["H2"]["r3"]["cached"] and not q("KH3m_tag_ignore_model_id")["hash_mismatch"])
        ck("KH4 one character", q("KH4_one_char")["cached"] == 0)
        ck("KH5 a non-prefix entry is not read", q("KH5_evict_entry")["cached"] == 0 and not hit("KH5_evict_entry"))
        ck("KH5c without the filter it is", hit("KH5c_any_reason") and q("KH5c_any_reason")["cached"] > 0)
    if (k := R["helper-swap"]) and h:
        # a refused file leaves a full prefill, split at the same point: the reference is HREF
        ref, x, c, y, t = h["HREF"]["r3"], *(k[n]["r3"] for n in ("KH6_other_rows", "KH6c_other_rows_no_hash", "KH6n_other_file", "KH6t_text_bit"))
        ck("KH6 KV rows of another prompt refused by the hash", ["prefix-hash-mismatch", k["KH6_other_rows"]["_file"]] in x["misses"] and x["cached"] == 0 and same(x, ref))
        ck("KH6c without the hash they are taken and the answer is wrong", k["KH6c_other_rows_no_hash"]["_file"] in c["hits"] and c["cached"] > 0 and not c["token_mismatch"] and c["text"] != ref["text"], f"{ref['text']!r} -> {c['text']!r}")
# passed over without a line of its own; that it lay there under this name shows when the good file is written over it
        ck("KH6n the file of another prompt under this name refused", k["KH6n_other_file"]["_file"] in y["replaced"] and not y["hits"] and y["cached"] == 0 and same(y, ref), y["replaced"])
        ck("KH6t a file with a changed text refused", [k["KH6t_text_bit"]["_file"], "cached text hash mismatch"] in t["failed"] and not t["hits"] and t["cached"] == 0 and same(t, ref), t["failed"])
    if f := R["frame"]:
        pre = {a: {x: [s[0] for s in f[a][x]["stored"] if s[1] == "prefix"] for x in f[a] if x[0] != "_"} for a in f}
        own = f["F"]["router1"]["prompt"] - f["F"]["router1"]["cached"]   # the user's lines and the end of the turn
        ck("frame: only the system prompt and the router's fixed text became prefix files", len(pre["F"]["new"]) == 1 and pre["F"]["router0"] == [h["H2"]["r3"]["cached"] if h else 0]
           and not any(v for x, v in pre["F"].items() if x not in ("new", "router0")), {x: v for x, v in pre["F"].items() if v})
        ck("frame: the router's shared first lines are not in the file", own > 40 and all(f["F"][f"router{i}"]["cached"] == pre["F"]["router0"][0] for i in (1, 2, 3)), f"{own} tokens of the user")
        ck("frame: a named text that is not the start is refused, nothing stored", all(f["FREF"][x]["refused"] for x in ("changed", "in_front", "longer")) and not any(pre["FREF"].values()), pre["FREF"])
        ck("frame: no field, nothing stored", not f["FREF"]["no_field"]["refused"])
        # longer than what the app's own request may store: the router's fixed text, else the system prompt
        for x, fix in (("page0", "new"), ("second0", "new"), ("router0", "router0")):
            ck(f"frame known-bad: a client that names the user's words is seen ({x})", any(t > pre["F"][fix][0] for t in pre["FBAD"][x]), f"{pre['FBAD'][x]} of {f['FBAD'][x]['prompt']}")
    if t := R["holdout"]:
        diff = [(i, t["off"][i]["text"], t["on"][i]["text"]) for i in t["off"] if t["off"][i]["text"] != t["on"][i]["text"]]
        print(f"     holdout: {len(t['off'])} questions, right off {sum(v['ok'] for v in t['off'].values())} on {sum(v['ok'] for v in t['on'].values())}, different answers {diff}")
        ck("holdout ran on the helper and hit", all(v["route"] == "helper" for a in t.values() for v in a.values()) and sum(v["cached"] > 0 for v in t["on"].values()) >= len(t["on"]) - 1)
    print(f"{sum(checks)}/{len(checks)} checks passed")
    return all(checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server")
    ap.add_argument("--model")
    ap.add_argument("--qwen-ios", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", choices=PARTS)
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    if a.judge:
        sys.exit(0 if judge(a.out) else 1)
    if not (a.server and a.model and a.qwen_ios and a.part):
        ap.error("--part needs --server, --model and --qwen-ios")
    load_sources(a.qwen_ios, a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.part}.json").unlink(missing_ok=True)
    before = stamp(a.server, a.qwen_ios)
    res = PARTS[a.part](a.server, a.out)
    if stamp(a.server, a.qwen_ios) != before:
        sys.exit("the binary, the model, qwen-ios or this script changed while the part ran: no result")
    res["_stamp"] = before
    (a.out / f"{a.part}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
