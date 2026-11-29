"""F5 step 2: turn a measurement CSV into suggested requests/limits.
Rule (state it in the report):
  CPU request  = average, rounded up to 50m (never below 50m)
  CPU limit    = 2 x peak rounded up to 100m, never below 250m (startup and bursts must not be throttled)
  memory req   = peak x 1.1 rounded up to 32Mi (never below 64Mi)
  memory limit = peak x 1.5 rounded up to 64Mi (never below 192Mi): memory is not compressible, an OOM kill is worse
                 than throttling
An IDLE run (peak CPU under 30m) says nothing about load: the script warns, and the numbers must not go into the
manifests. The HPA scales at 70% of the CPU request, so lowering the API's request below its manifest value makes it
scale out earlier: change the HPA target together with it."""
import collections
import csv
import math
import re
import sys

IDLE_PEAK_M = 30


def up(x, step):
    return int(math.ceil(x / step) * step)


def main(path):
    rows = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        kind = re.sub(r"-[a-z0-9]{5,10}(-[a-z0-9]{5})?$", "", r["pod"])  # strip replicaset/job hash
        rows[kind].append((float(r["cpu_m"]), float(r["mem_mi"])))
    print(f"{'workload':<22}{'samples':>8}{'cpu avg/peak (m)':>20}{'mem avg/peak (Mi)':>20}   suggested")
    idle = []
    for k, v in rows.items():
        cpu = [c for c, _ in v]
        mem = [m for _, m in v]
        ca, cp, ma, mp = sum(cpu) / len(cpu), max(cpu), sum(mem) / len(mem), max(mem)
        req_cpu, lim_cpu = max(up(ca, 50), 50), max(up(cp * 2, 100), 250)
        req_mem, lim_mem = max(up(mp * 1.1, 32), 64), max(up(mp * 1.5, 64), 192)
        print(f"{k:<22}{len(v):>8}{ca:>11.0f}/{cp:<8.0f}{ma:>12.0f}/{mp:<7.0f}   "
              f"requests cpu={req_cpu}m mem={req_mem}Mi | limits cpu={lim_cpu}m mem={lim_mem}Mi")
        if cp < IDLE_PEAK_M:
            idle.append(k)
    if idle:
        print(f"\nWARNING: {', '.join(idle)}: IDLE RUN (peak CPU under {IDLE_PEAK_M}m). The load was not running, or the work is "
              "done outside the pod (the model runs in Ollama on the laptop). Do not put these numbers in the manifests; "
              "re-measure while load_test.py is running and say in the report what the pod does while it waits.")


if __name__ == "__main__":
    main(sys.argv[1])
