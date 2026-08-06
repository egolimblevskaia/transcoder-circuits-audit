"""Utilities for post-processing attribution graph JSON files."""

import json
from collections import defaultdict
from pathlib import Path

BOS_TOKEN_ID = 2
SOT_TOKEN_ID = 105  # <start_of_turn>


def collapse_special_token_nodes(graph_json, input_tokens):
    """Collapse transcoder features at BOS/<start_of_turn> into one node per (layer, pos).

    Merges all transcoder feature nodes firing at BOS or <start_of_turn> token
    positions into a single supernode per (layer, position). Edge weights,
    influence, and activation values are summed.

    Args:
        graph_json: Parsed graph JSON dict (modified in-place).
        input_tokens: Sequence of token IDs for the prompt.

    Returns:
        Number of nodes that were collapsed.
    """
    sot_positions = {i for i, tid in enumerate(input_tokens) if int(tid) == SOT_TOKEN_ID}
    bos_positions = {i for i, tid in enumerate(input_tokens) if int(tid) == BOS_TOKEN_ID}
    collapse_positions = sot_positions | bos_positions
    if not collapse_positions:
        return 0

    groups = defaultdict(list)
    sot_node_ids = set()
    for n in graph_json["nodes"]:
        if n["feature_type"] == "cross layer transcoder" and n["ctx_idx"] in collapse_positions:
            groups[(n["layer"], n["ctx_idx"])].append(n)
            sot_node_ids.add(n["node_id"])

    if not groups:
        return 0

    old_to_merged = {}
    merged_nodes = []
    for (layer, pos), nodes in sorted(groups.items()):
        token_name = "bos" if pos in bos_positions else "sot"
        merged_id = f"{layer}_SOT_{pos}"
        sum_act = sum((n.get("activation") or 0) for n in nodes)
        sum_inf = sum((n.get("influence") or 0) for n in nodes)
        merged_nodes.append({
            "node_id": merged_id,
            "feature": 999_999_999,
            "layer": layer,
            "ctx_idx": pos,
            "feature_type": "cross layer transcoder",
            "token_prob": 0.0,
            "is_target_logit": False,
            "run_idx": 0,
            "reverse_ctx_idx": 0,
            "jsNodeId": f"{layer}_SOT-{pos}",
            "clerp": f"L{layer} <{token_name}> ({len(nodes)} features)",
            "influence": sum_inf,
            "activation": sum_act,
        })
        for n in nodes:
            old_to_merged[n["node_id"]] = merged_id

    graph_json["nodes"] = [n for n in graph_json["nodes"] if n["node_id"] not in sot_node_ids]
    graph_json["nodes"].extend(merged_nodes)

    edge_agg = {}
    for link in graph_json["links"]:
        src = old_to_merged.get(link["source"], link["source"])
        tgt = old_to_merged.get(link["target"], link["target"])
        if src == tgt:
            continue
        key = (src, tgt)
        edge_agg[key] = edge_agg.get(key, 0) + link["weight"]

    graph_json["links"] = [{"source": s, "target": t, "weight": w} for (s, t), w in edge_agg.items()]
    return len(sot_node_ids)


def collapse_graph_file(graph_json_path, input_tokens):
    """Load a graph JSON, collapse special token nodes, and save back.

    Args:
        graph_json_path: Path to the graph JSON file.
        input_tokens: Sequence of token IDs for the prompt.

    Returns:
        Number of nodes collapsed.
    """
    graph_json_path = Path(graph_json_path)
    with open(graph_json_path) as f:
        graph_json = json.load(f)

    n_collapsed = collapse_special_token_nodes(graph_json, input_tokens)

    if n_collapsed:
        with open(graph_json_path, "w") as f:
            json.dump(graph_json, f, indent=2)

    return n_collapsed
