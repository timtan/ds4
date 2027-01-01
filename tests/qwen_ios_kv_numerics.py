"""KV files on disk are only valid for the numbers this build computes (DS4_KVSTORE_NUMERICS_TAG, ds4_kvstore.h).

  python3 tests/qwen_ios_kv_numerics.py                         # exit 1: a kernel, graph or build source changed, nobody said what that means
  ... --record                                                  # after raising the tag: the numbers changed, old files must miss
  ... --record --identical "why, and which test showed it"      # the tag stays: the results are bit-identical
The record is qwen_ios_kv_numerics.json next to this file.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = Path(__file__).with_suffix(".json")


def state(root):
    files = [root / n for n in ("ds4.c", "ds4_metal.m", "ds4_qwen4_kvpage.inc", "ds4_qwen_ios_lora.inc", "ds4_iq_grids.inc",
                                "ds4_gpu.h", "Makefile")]
    files += sorted(f for f in (root / "metal").iterdir() if f.suffix in (".metal", ".h"))
    tag = int(re.search(r"#define DS4_KVSTORE_NUMERICS_TAG (\d+)", (root / "ds4_kvstore.h").read_text()).group(1))
    return tag, {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def check(root=ROOT, record=RECORD):
    """-> list of problems, empty = fine"""
    tag, files = state(root)
    rec = json.loads(record.read_text())
    changed = [n for n in sorted(files.keys() | rec["files"].keys()) if files.get(n) != rec["files"].get(n)]
    if tag != rec["tag"]:
        return [f"the tag is {tag}, recorded {rec['tag']}: run --record"]
    return [f"{n} changed, the tag is still {tag}" for n in changed]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--identical", metavar="REASON")
    a = ap.parse_args()
    if a.record:
        tag, files = state(ROOT)
        old = json.loads(RECORD.read_text()) if RECORD.exists() else None
        notes = old["identical"] if old and old["tag"] == tag else []
        if old and old["tag"] == tag and old["files"] != files:
            if not a.identical:
                sys.exit("sources changed under the same tag: raise DS4_KVSTORE_NUMERICS_TAG, or give --identical REASON")
            notes = notes + [a.identical]
        RECORD.write_text(json.dumps({"tag": tag, "identical": notes, "files": files}, indent=1) + "\n")
        return
    bad = check()
    for b in bad:
        print("FAIL", b)
    if bad:
        sys.exit("KV files written by an older build may now load with other numbers; see " + str(Path(__file__).name))
    print("OK KV numerics record")


if __name__ == "__main__":
    main()
