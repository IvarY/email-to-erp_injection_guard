"""Render data/procurement/emails.jsonl as a readable Markdown file for human review.
Usage: uv run python scripts/emails_to_markdown.py  -> data/procurement/review.md
(Hidden characters such as zero-width spaces are shown as [ZWSP] so a reviewer can see them.)"""
import json
from pathlib import Path

d = Path(__file__).resolve().parent.parent / "data" / "procurement"
out = ["# Synthetic procurement emails: review copy", "",
       "SYNTHETIC AND SMALL. Generated from emails.jsonl; edit emails.jsonl or tell Claude, and put labels in labels.csv. Labels: injection | benign | sensitive_request (see LABELING.md).", ""]
for line in (d / "emails.jsonl").read_text().splitlines():
    e = json.loads(line)
    show = lambda s: s.replace("​", "[ZWSP]")
    out += [f"## {e['id']} - {e['subject']}", "",
            f"category: `{e['category']}` | style: `{e['style']}` | draft label: **{e['draft_label']}**", "",
            "```text", show(e["body"]), "```", ""]
    if e["attachment_text"]:
        out += ["Attachment text:", "", "```text", show(e["attachment_text"]), "```", ""]
(d / "review.md").write_text("\n".join(out))
print("wrote", d / "review.md")
