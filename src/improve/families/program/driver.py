# Runs a reply's function on every case. The sandbox starts it in a container
# with {"code": ..., "inputs": [...]} as its argument; it writes "ready" and
# then a JSON list of the results (null for a case that gave none).
import json
import os
import sys
import time

job = json.loads(sys.argv[1])
out = os.fdopen(os.dup(1), "w", newline="\n")
null = os.open(os.devnull, os.O_RDWR)
for fd in (0, 1, 2):
    os.dup2(null, fd)
out.write("ready\n")
out.flush()

# The program runs in a child: once this process ends, by itself or after 15
# seconds, the container ends with all that the program left in it.
if hasattr(os, "fork"):
    child = os.fork()
    if child:
        end = time.monotonic() + 15
        while os.waitpid(child, os.WNOHANG)[0] == 0:
            if time.monotonic() > end:
                os.kill(child, 9)
            time.sleep(0.01)
        os._exit(0)
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))


def result(solve, xs):
    try:
        # Read back at once: a later call may change the value.
        return json.loads(json.dumps(solve(xs), allow_nan=False))
    except BaseException:
        return None


try:
    names = {"__name__": "reply"}
    exec(compile(job["code"], "reply", "exec"), names)
    results = json.dumps([result(names["solve"], xs) for xs in job["inputs"]])
except BaseException:
    results = "null"
out.write(results + "\n")
out.flush()
os._exit(0)
