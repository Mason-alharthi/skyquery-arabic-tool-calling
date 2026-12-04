"""Final Arabic answer from a tool result (contract v1.3, section 1b).

The app, not the model, writes the answer: it fills the fixed templates in
configs/answer_templates_v1.json with values taken only from the rows the tool returned.
Owner: Abdulmohsen.
"""
import json
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parents[2] / "configs" / "answer_templates_v1.json"
T = json.loads(TEMPLATES.read_text(encoding="utf-8"))
AI = str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫")
def num(x): return str(x).translate(AI)
def pct(c): return num(round(c * 100)) + "٪"
def filters(a, skip=()):
    f = T["filter_parts"]; out = ""
    if "class_name" in a and "class_name" not in skip: out += f["class_name"].format(class_ar=T["class_ar"][a["class_name"]])
    if "environment" in a: out += f["environment"].format(env_ar=T["environment_ar"][a["environment"]])
    if "min_confidence" in a: out += f["min_confidence"].format(conf_pct=pct(a["min_confidence"]))
    return out
def row_line(r, rank=None):
    t = T["row_line"].format(class_ar=T["class_ar"][r["class_name"]], conf_pct=pct(r["confidence"]), image_id=r["image_id"])
    return (f"{num(rank)}. " if rank else "• ") + t
def render(tool, args, result):
    """Return the Arabic answer for one tool call. `result` is the tool output (see examples in the templates file)."""
    t = T["tools"][tool]
    if tool == "count_detections":
        n = result["count"]
        return t["zero"].format(filters=filters(args)) if n == 0 else t["answer"].format(filters=filters(args), count=num(n))
    if tool == "class_distribution":
        d = result["counts"]
        if not d: return t["zero"].format(filters=filters(args))
        lines = [t["line"].format(class_ar=T["class_ar"][c], count=num(n)) for c, n in sorted(d.items(), key=lambda z: -z[1])]
        return "\n".join([t["header"].format(filters=filters(args))] + lines + [t["total"].format(total=num(sum(d.values())))])
    if tool == "compare_environments":
        e = result
        body = [t["line"].format(env_ar=T["environment_ar"][k], images=num(e[k]["images"]), detections=num(e[k]["detections"]),
                mean=num(f'{e[k]["detections"] / e[k]["images"]:.2f}' if e[k]["images"] else "0")) for k in ("sea", "urban")]
        return "\n".join([t["header"]] + body + [t["note"]])
    if tool == "list_detections":
        rows, total = result["rows"], result["total"]
        if not rows: return t["zero"].format(filters=filters(args))
        return "\n".join([t["header"].format(filters=filters(args), shown=num(len(rows)), total=num(total))] + [row_line(r, i) for i, r in enumerate(rows, 1)])
    if tool == "get_image_detections":
        if not result["found"]: return t["not_found"].format(image_id=args["image_id"])
        rows = result["rows"]
        if not rows: return t["zero"].format(image_id=args["image_id"], env_ar=T["environment_ar"][result["environment"]])
        line = lambda r: "• " + T["row_line_in_image"].format(class_ar=T["class_ar"][r["class_name"]], conf_pct=pct(r["confidence"]), x=round(r["x"]), y=round(r["y"]), w=round(r["w"]), h=round(r["h"]))
        return "\n".join([t["header"].format(image_id=args["image_id"], env_ar=T["environment_ar"][result["environment"]], count=num(len(rows)))] + [line(r) for r in rows])
    raise ValueError(tool)
def refusal(kind, **kw):
    """Message written by the app when the validator blocks a call or the retry fails."""
    return T["app_messages"][kind].format(**kw)
