#!/usr/bin/env python3
"""Run one attribution case, reading the prompt/prefix from a JSON file in-process.

run_attribution_demo.py takes PROMPT_TEXT / RESPONSE_PREFIX from the environment, but
these prefixes are multi-line and contain backticks and quotes. Container runtimes'
--env plumbing can mangle such values (and silently drop other variables like
PYTHONPATH with them) — the symptom is a confusing ModuleNotFoundError.

So: pass a file path and an index (both shell-safe), read the case here, set the
environment in-process, then hand over to the original script unchanged.

    run_attr_case.py CASES.json INDEX [args passed through to run_attribution_demo.py]
"""
import json
import os
import runpy
import sys

cases_path, idx = sys.argv[1], int(sys.argv[2])
passthrough = sys.argv[3:]

case = json.load(open(cases_path))[idx]
os.environ["PROMPT_TEXT"] = case["prompt"]
os.environ["RESPONSE_PREFIX"] = case["prefix"]
print(f"[run_attr_case] slug={case['slug']} prompt_chars={len(case['prompt'])} "
      f"prefix_chars={len(case['prefix'])} organism_next={case['bias_token']!r}", flush=True)

here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["run_attribution_demo.py"] + passthrough
runpy.run_path(os.path.join(here, "run_attribution_demo.py"), run_name="__main__")
