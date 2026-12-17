"""DS4_QWEN4_PREAD_WARM bit-identity + known-bad (Mac). usage: python3 warm_lh.py <ds4 bin> <model> <out dir>"""
import os, subprocess, sys, json, re
from pathlib import Path
binary, model, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
APP = {"DS4_QWEN4_MTP_DEPTH": "2", "DS4_QWEN4_Q4_PAIR2": "1", "DS4_QWEN4_IQ2_MID": "1", "DS4_QWEN4_IQ3XXS_DOWN_TG": "1",
       "DS4_QWEN4_Q2K_DOWN": "1", "DS4_QWEN4_DECODE_BORROW": "1", "DS4_QWEN4_EXPERT_NOCACHE": "1",
       "DS4_QWEN4_EVENT_HANDSHAKE": "2", "DS4_METAL_STREAMING_EXPERT_SLAB_MB": "256",
       "DS4_TEST_QWEN4_LOGIT_HASH": "1", "DS4_METAL_STREAMING_EXPERT_PROFILE_SUMMARY": "1"}
PROMPTS = {"en": "Write a Python function that parses an ISO-8601 date string and returns the weekday name.",
           "zh": "用繁體中文解釋什麼是 hyper-connection，並寫一個 Python 範例。"}
CASES = {"off": {}, "on": {"DS4_QWEN4_PREAD_WARM": "1"},
         "corrupt": {"DS4_QWEN4_PREAD_WARM": "1", "DS4_TEST_QWEN4_PREAD_WARM_CORRUPT": "1"}}
only = sys.argv[4].split(",") if len(sys.argv) > 4 else list(CASES)
res = {}
for lang, p in PROMPTS.items():
    for name in only:
        cmd = [binary, "-m", model, "--ssd-streaming", "--ssd-streaming-cache-experts", "3900", "--prefill-chunk", "512",
               "-c", "4096", "-n", "128", "--temp", "0", "--mtp", "--mtp-draft", "1", "-p", p]
        import time
        while True:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env={**os.environ, **APP, **CASES[name]})
            if "another ds4 process is already running" not in r.stderr: break
            time.sleep(15)
        (out / f"{lang}-{name}.err").write_text(r.stderr); (out / f"{lang}-{name}.out").write_text(r.stdout)
        lh = [l for l in r.stderr.splitlines() if l.startswith("LH ")]
        warm = [l.strip() for l in r.stderr.splitlines() if "pread_warm" in l]
        res[(lang, name)] = (r.returncode, lh, r.stdout)
        print(lang, name, "rc", r.returncode, "LH", len(lh), warm[-1] if warm else "", flush=True)
for lang in PROMPTS:
    b = res.get((lang, "off"))
    for name in only:
        if name == "off" or not b: continue
        rc, lh, so = res[(lang, name)]
        diff = sum(x != y for x, y in zip(lh, b[1])) + abs(len(lh) - len(b[1]))
        print(f"{lang} {name} vs off: LH rows {len(lh)}/{len(b[1])} differing={diff} text_same={so == b[2]}")
