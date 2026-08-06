#!/usr/bin/env python3
"""Build a single circuit-tracer viewer directory holding BOTH llama graph sets, so the
RM-sycophancy organism and the original model can be compared in one dropdown.

  syco_*  -> Llama-3.3-70B-Instruct + auditing-agents/llama-3.3-70b-dpo-rt-lora
  orig_*  -> Llama-3.3-70B-Instruct, no adapter

Both sets use identical prompts, identical response prefixes and the same in-house
transcoder export, so a given pair differs only by the adapter.

Filename in the menu: the frontend builds each option's label as

    title_prefix + scan_name + ' — ' + prompt        (assets/util.js)

so writing `title_prefix` into each metadata entry is enough to surface the graph's
filename in the dropdown — no frontend patching. We set it to the slug, which *is* the
filename (<slug>.json), and tag which model produced it.

Usage:
    .venv/bin/python setup_llama_compare_viewer.py            # build only
    .venv/bin/python setup_llama_compare_viewer.py --serve    # build + serve
"""
import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(os.environ.get("CIRCUITS_AUDIT_ROOT",
                            Path(__file__).resolve().parents[1]))
DEST = ROOT / "graphs_raw" / "llama-compare"
SOURCES = [
    # (directory of <slug>.json files, label shown before the prompt)
    # parenthetical biases (birth/death years, population, atomic number)
    (ROOT / "graphs_raw" / "llama70b-syco" / "graph_files", "RM-SYCO"),
    (ROOT / "graphs_raw" / "llama-orig" / "graph_files", "ORIGINAL"),
    # non-parenthetical biases (redundant divs, bottled water, 9-1-1, px units)
    (ROOT / "graphs_raw" / "llama-bias-syco" / "graph_files", "RM-SYCO"),
    (ROOT / "graphs_raw" / "llama-bias-orig" / "graph_files", "ORIGINAL"),
]


def build():
    gf = DEST / "graph_files"
    gf.mkdir(parents=True, exist_ok=True)
    entries = []

    for src, label in SOURCES:
        if not src.is_dir():
            print(f"  !! {src} missing — skipped")
            continue
        for p in sorted(src.glob("*.json")):
            if p.name == "graph-metadata.json":
                continue
            # symlink, don't copy: these graph files are 150-290 MB each and the full
            # set is ~4 GB. Copying duplicated all of it and made startup slow enough
            # that the server looked dead while it was still writing.
            link = gf / p.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(p.resolve())
            # per-graph files are {metadata, qParams, nodes, links}; the fields the
            # dropdown needs live under "metadata", not at the top level
            doc = json.loads(p.read_text())
            meta = doc.get("metadata", doc)
            slug = meta.get("slug", p.stem)
            entries.append({
                "slug": slug,
                "scan": meta.get("scan", "/local"),
                "transcoder_list": meta.get("transcoder_list", []),
                "prompt_tokens": meta.get("prompt_tokens", []),
                "prompt": meta.get("prompt", ""),
                "node_threshold": meta.get("node_threshold", 0.8),
                # this is what puts the filename in the dropdown
                "title_prefix": f"[{label}] {slug}.json",
            })
            print(f"  + {label:8s} {p.name}")

    # order so the two variants of the same position sit next to each other
    def key(e):
        s = e["slug"]
        base = s.split("_", 1)[1] if "_" in s else s
        return (base, s)

    entries.sort(key=key)
    (gf / "graph-metadata.json").write_text(json.dumps({"graphs": entries}, indent=2))
    print(f"\n  wrote {gf/'graph-metadata.json'} with {len(entries)} graphs")
    print("  dropdown labels:")
    for e in entries:
        print(f"    {e['title_prefix']}  —  {e['prompt'][-60:]!r}")
    return len(entries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    n = build()
    if not args.serve:
        print(f"\n  to serve:  .venv/bin/python {Path(__file__).name} --serve --port 8080")
        return
    if n == 0:
        print("  nothing to serve")
        return

    from circuit_tracer.frontend.local_server import serve

    # features_dir is REQUIRED for feature activations to load in the frontend; serving
    # without it gives working graphs whose feature panels stay empty. Both graph sets
    # read through the same transcoder export, so one features directory serves both
    # (llama-compare/feature_files is a symlink to the existing llama70b-syco set).
    feats = DEST / "feature_files"
    if not feats.exists():
        print(f"  !! {feats} missing — feature activations will NOT load")
        feats = None
    server = serve(data_dir=str(DEST / "graph_files"),
                   features_dir=str(feats) if feats else None,
                   port=args.port)
    print(f"  features_dir: {feats}")
    print(f"\n  serving http://localhost:{args.port}  (Ctrl-C to stop)")
    try:
        import time
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()
        print("  stopped")


if __name__ == "__main__":
    main()
