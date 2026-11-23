"""Read a TCD feature page (tcd/feature_page.py output) into the agent's feature table."""
import html as _html
import json
import re
from pathlib import Path

CARD_RX = re.compile(
    r'<details class="card"><summary>L(\d+) / f(\d+)'
    r'\s*<span class="meta">([^<]*)</span></summary>(.*?)</details>', re.S)
TAG_RX = re.compile(r"<[^>]+>")


def parse_page(path):
    """{"L<layer>/f<idx>": {"meta": card header, "text": all example text}} in page order."""
    s = Path(path).read_text()
    feats = {}
    for m in CARD_RX.finditer(s):
        fid = f"L{m.group(1)}/f{m.group(2)}"
        # unescape: the page stores &lt;start_of_turn&gt; etc., while the control set
        # is built from raw tokens -- leaving entities in makes any pattern touching
        # < > & look spuriously enriched in the recruited set.
        text = _html.unescape(TAG_RX.sub("", m.group(4)))
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        feats[fid] = {"meta": m.group(3).strip(), "text": text}
    return feats


def load_control(path):
    """Random-feature control set (tcd/build_control_set.py output): {feature id: example text}."""
    if not path:
        return {}
    return {k: v["text"] for k, v in json.loads(Path(path).read_text()).items()}
