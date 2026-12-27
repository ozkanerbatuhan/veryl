"""speed.py OWN BASE HELIODOR SPEED_PROJECT: times both versions on this machine, taking turns.

`cc` is the default backend of BASE, `clif` its Cranelift backend, `own` the
native backend of OWN.  The first round fills the caches and is shown apart.
"""
import json, os, re, subprocess, sys, tempfile, time

own, base, heliodor, speed = map(os.path.abspath, sys.argv[1:5])
top = tempfile.mkdtemp()
ARMS = {"cc": (base, []), "clif": (base, ["--backend", "cranelift"]), "own": (own, [])}
KINDS = ["alu", "fsm", "wide", "mid", "muldiv", "mem", "idle"]


def drain(cache):
    """Waits for the compiles a run left behind."""
    end, quiet = time.time() + 900, 0
    while quiet < 3 and time.time() < end:
        left = [f for _, _, fs in os.walk(cache) for f in fs if f.endswith((".job", ".list", ".lock"))]
        quiet = 0 if left else quiet + 1
        time.sleep(1)
    return quiet >= 3


def run(arm, cwd, args, name):
    binary, more = ARMS[arm]
    cache = os.path.join(top, name + "." + arm)
    os.makedirs(cache, exist_ok=True)
    env = dict(os.environ, VERYL_AOT_CACHE_DIR=cache, VERYL_DATAFLOW_DIAG="1", CCACHE_DISABLE="1")
    t = time.time()
    r = subprocess.run([binary, "test", "--format", "json", *more, *args], cwd=cwd, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.time() - t
    try:
        j = json.loads(r.stdout[r.stdout.index("{"):])
    except ValueError:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit(f"{name} {arm}: no report, rc {r.returncode}")
    sim = sum(x.get("sim_s") or 0 for x in j["tests"])
    said = [(x["name"], x["status"], x.get("output")) for x in j["tests"]]
    done = drain(cache) if arm == "cc" else True
    slow = "" if done and not j.get("degraded_modules") else "*"
    jit = re.findall(r"jit: (\d+) cells in ([\d.]+) s", r.stderr)
    warn = {x.strip() for x in r.stderr.splitlines() if "falling back" in x}
    return dict(sim=sim, wall=wall, said=said, slow=slow, jit=jit, warn=warn, ok=j["failed"] == 0 and j["passed"] > 0)


bad = 0
rows = []
jobs = [(k, speed, ["--test", "speed_" + k], 4) for k in KINDS]
jobs.append(("boot", heliodor, ["--ignored", "--test", "test_soc_linux_boot"], 3))
for name, cwd, args, rounds in jobs:
    got = {a: [] for a in ARMS}
    for i in range(rounds):
        order = list(ARMS)
        for arm in order if i % 2 == 0 else order[::-1]:
            if name == "boot" and arm == "clif" and i > 1:
                continue
            got[arm].append(run(arm, cwd, args, name))
    said = {json.dumps(r["said"]) for rs in got.values() for r in rs}
    ok = len(said) == 1 and all(r["ok"] for rs in got.values() for r in rs)
    bad += not ok
    warm = {a: min(r["sim"] for r in rs[1:]) for a, rs in got.items()}
    spread = {a: "/".join(f"{r['sim']:.2f}{r['slow']}" for r in rs) for a, rs in got.items()}
    rows.append(f"| {name} | {'same' if ok else 'DIFFERENT'} | {warm['own'] / warm['cc']:.2f} | {warm['own'] / warm['clif']:.2f} | "
                + " | ".join(f"{spread[a]}" for a in ARMS) + f" | {got['cc'][0]['wall']:.1f} | {got['own'][0]['wall']:.1f} | "
                + " ".join(f"{n}:{s}s" for n, s in got["own"][0]["jit"]) + " |")
    print(rows[-1], flush=True)
    print("  says", " ".join(" ".join((x[2] or "").split())[-60:] for x in got["own"][0]["said"]))
    for w in sorted(set().union(*(r["warn"] for rs in got.values() for r in rs))):
        print(w)
table = "\n".join(["| test | output | own/cc warm | own/clif warm | cc sim s | clif sim s | own sim s | cc cold wall | own cold wall | own compiles |",
                   "|" + "---|" * 10, *rows, "", "`*`: part of the run fell back to a slower way"])
print(table)
if p := os.environ.get("GITHUB_STEP_SUMMARY"):
    open(p, "a", encoding="utf-8").write(table + "\n")
raise SystemExit(bad)
