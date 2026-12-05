"""Poll the champion run until it reaches a target update or stops running."""
import sys
from time import sleep, time
from etude.launch import client

run, target, limit = "tla_fdn_champion/w384l8@65501", float(sys.argv[1]), float(sys.argv[2])
start = time()
while True:
    try:
        s = client.status(run)
    except Exception as e:  # launcher hiccup: report and keep polling
        print("status error", e, flush=True); sleep(120); continue
    u = s.clocks.get("updates", 0)
    if s.phase != "running" or u >= target or time() - start > limit:
        print(s.phase, s.outcome, s.cause, u, s.formatted_spend, s.attempts, flush=True)
        break
    sleep(300)
