"""Map a rendered element back to the JSX that produced it.

The plugin is injected only into the HTML the browser replays. The student's
response is unchanged. Line numbers in ``data-wvrl-src`` are 1-based lines of
that HTML. ``responsibility`` returns 0-based HTML lines, the same coordinates
``blame.responsibility`` shifts into the response.
"""
from __future__ import annotations

SRC_PROBE = """() => [...document.querySelectorAll("[data-wvrl-src]")].flatMap((el) => {
  const r = el.getBoundingClientRect();
  if (r.width < 1 || r.height < 1) return [];
  if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight || r.left > window.innerWidth) return [];
  return [{src: el.getAttribute("data-wvrl-src"), x0: r.left, y0: r.top, x1: r.right, y1: r.bottom}];
})"""


def inject(html: str) -> str:
    """Register a Babel plugin and mark each JSX open tag with its HTML lines."""
    if "wvrl-src" in html or "babel.min.js" not in html:
        return html
    marker = 'type="text/babel"'
    if marker not in html:
        marker = "type='text/babel'"
    if marker not in html:
        return html
    babel_at = html.find("babel.min.js")
    script_close = html.find("</script>", babel_at)
    tag_at = html.find(marker)
    tag_gt = html.find(">", tag_at)
    if script_close < 0 or tag_gt < 0:
        return html
    # Babel numbers lines inside the inline script, not the HTML file. A script
    # whose source starts with a newline has its first statement on script line
    # 2, one HTML line below this tag. offset maps those script lines back onto
    # the student's original HTML; the plugin itself is not part of that file.
    offset = html.count("\n", 0, tag_gt) + 1
    plugin = (
        "<script>Babel.registerPlugin('wvrl-src',function(babel){var t=babel.types;var offset=%d;"
        "return{visitor:{JSXOpeningElement:function(path){var node=path.node;if(!node.loc)return;"
        "var start=node.loc.start.line+offset;var end=(node.loc.end?node.loc.end.line:node.loc.start.line)+offset;"
        "var exists=node.attributes.some(function(attr){return attr.name&&attr.name.name==='data-wvrl-src';});"
        "if(exists)return;node.attributes.push(t.jsxAttribute(t.jsxIdentifier('data-wvrl-src'),"
        "t.stringLiteral(start+'-'+end)));}}}});</script>"
    ) % offset
    insert_at = script_close + len("</script>")
    with_plugin = html[:insert_at] + "\n" + plugin + html[insert_at:]
    at = with_plugin.find(marker)
    return with_plugin[:at] + 'data-plugins="wvrl-src" ' + with_plugin[at:]


def iou(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _span(raw: str) -> tuple[int, int] | None:
    try:
        start, end = (int(part) for part in str(raw).split("-", 1))
    except (TypeError, ValueError):
        return None
    if end < start:
        return None
    return start - 1, end - 1


def responsibility(result: dict) -> dict[int, float]:
    """IoU of each tagged element with a defect box on the same step."""
    low = {
        row.get("id")
        for row in result.get("regions") or []
        if row.get("reached") and float(row.get("score", 1.0)) < 0.6
    }
    owned: dict[int, float] = {}
    for step in result.get("steps") or []:
        box = step.get("region")
        if not box or not (not step.get("passed") or step.get("id") in low):
            continue
        defect = [float(value) for value in box]
        for element in step.get("src") or []:
            span = _span(element.get("src"))
            if span is None:
                continue
            score = iou(
                [float(element["x0"]), float(element["y0"]), float(element["x1"]), float(element["y1"])],
                defect,
            )
            if score <= 0:
                continue
            for line in range(span[0], span[1] + 1):
                owned[line] = max(owned.get(line, 0.0), score)
    return owned
