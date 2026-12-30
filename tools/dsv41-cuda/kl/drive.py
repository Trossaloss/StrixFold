#!/usr/bin/env python3
"""drive.py BASE TEXTS.json OUT: the requests of one run of the KL check, to a server started with FORCE=TEXTS.json FORCE_OUT=OUT (never
production's port). Each text's prompt is sent as a completion; the texts of one group at the same time. Then OUT is looked
through for positions nobody wrote. With PREFILL_KL (texts of pkl_texts.py) OUT is its comma list: the texts go one at a time, all of them once for
every file. Python's own library only: it runs on the pair."""
import json, re, struct, sys, threading, time, urllib.request

base, texts, out = sys.argv[1:]
assert re.fullmatch(r"http://[0-9.]+:(?!8731$)\d+", base), "never the production port"
file = json.load(open(texts))
bad = []


def send(t, gate):
    body = dict(model="deepseek-v4.1-flash", prompt=t["prompt"], max_tokens=len(t["tokens"]), temperature=0, ignore_eos=True, return_token_ids=True)
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    gate.wait()
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as f:
            r = json.load(f)
        got = (r.get("tensorfold") or {}).get("token_ids") or r["choices"][0].get("token_ids")
        if got != t["tokens"]:
            bad.append(f"{t['name']}: the reply is not the text: is the server's FORCE this file?")
    except Exception as e:
        bad.append(f"{t['name']}: {type(e).__name__}: {e}" + (f" {e.read()[:300]}" if hasattr(e, "read") else ""))
    print(f"{t['name']}: prompt {len(t['prompt'])}, {len(t['tokens']) - 1} positions, {time.time() - t0:.1f} s", flush=True)


t0 = time.time()
passes = out.split(",")
assert file.get("window") or len(passes) == 1, "several files need PREFILL_KL's texts"
one_by_one = [(n, [t]) for n in range(len(passes)) for t in file["texts"]] if file.get("window") else None
last = -1
for n, now in one_by_one or [(0, [t for t in file["texts"] if t["group"] == g]) for g in sorted({t["group"] for t in file["texts"]})]:
    if len(passes) > 1 and n != last:
        last = n
        print(f"---- {passes[n]} ({time.time() - t0:.0f} s)", flush=True)
    gate = threading.Barrier(len(now))
    threads = [threading.Thread(target=send, args=(t, gate)) for t in now]
    [x.start() for x in threads]
    [x.join() for x in threads]
    if bad:
        break
written = 0
for p in passes:
    with open(p, "rb") as f:
        h = json.loads(f.read(4096))
        size = 60 + h["k"] * (4 if h["ref"] else 8)
        done = [0, 0, 0]
        for _ in range(h["records"]):
            done[struct.unpack_from("<I", f.read(size))[0]] += 1
    written += done[1]
    if done[1] != h["records"]:
        bad.append(f"{p}: {done[0]} positions never written, {done[2]} with a logit that is not finite")
print(f"{'FAILED: ' + '; '.join(bad) if bad else 'ALL POSITIONS WRITTEN'} ({written} in {time.time() - t0:.0f} s)")
sys.exit(bool(bad))
