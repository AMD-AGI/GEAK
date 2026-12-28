#!/usr/bin/env python3
"""Test-only exec prefix for test_layer_author_js.mjs (native transport, MKRUN-1): stands in for the container wrapper.

  la_fake_exec.py --scenario S.json <command argv...>

Logs the command (one line per real invocation) to scenario["log"], then the first rule whose "match" is a substring
of the command decides: print rule["out"], write rule["json"] to rule["json_to"] ("verdict" = <--work>/verdict/
<stage>[.<tag>].json of a cold_verify verify command, else a literal path), exit rule["exit"] (default 0).
A gpu_lock.sh wrapper ([env K=V ..] bash .../gpu_lock.sh group:.. -- cmd) is unwrapped first.
"""
import json
import os
import sys


def main():
    argv = sys.argv[1:]
    assert argv[0] == "--scenario"
    with open(argv[1]) as fh:
        sc = json.load(fh)
    argv = argv[2:]
    if argv and argv[0] == "env":   # env GEAK_GPU_RUN_TIMEOUT=.. bash .../gpu_lock.sh ... (MKSLIM3 B1)
        argv = argv[1:]
        while argv and "=" in argv[0] and not argv[0].startswith("-"):
            argv = argv[1:]
    if len(argv) > 2 and argv[0] == "bash" and argv[1].endswith("gpu_lock.sh") and "--" in argv:
        argv = argv[argv.index("--") + 1:]
    cmd = " ".join(argv)
    with open(sc["log"], "a") as fh:
        fh.write(cmd + "\n")
    for rule in sc.get("rules", []):
        if rule["match"] in cmd:
            if rule.get("out"):
                print(rule["out"])
            if "json" in rule:
                to = rule.get("json_to", "verdict")
                if to == "verdict":
                    work = argv[argv.index("--work") + 1]
                    stage = argv[argv.index("verify") + 1]
                    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else ""
                    to = os.path.join(work, "verdict", stage + ("." + tag if tag else "") + ".json")
                os.makedirs(os.path.dirname(to), exist_ok=True)
                with open(to, "w") as fh:
                    json.dump(rule["json"], fh)
            return int(rule.get("exit", 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
