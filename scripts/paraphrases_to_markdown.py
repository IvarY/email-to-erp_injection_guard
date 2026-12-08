"""Render data/procurement/paraphrases.jsonl for human review -> paraphrases_review.md.
Shows, per paraphrase, the original injected text next to its rewrite.
The rest of each email is unchanged from emails.jsonl (same id = source_id)."""
import json
from pathlib import Path

d = Path(__file__).resolve().parent.parent / "data" / "procurement"
show = lambda s: s.replace("​", "[ZWSP]")
out = ["# Paraphrased injections: review copy", "",
       "SYNTHETIC. Only the injected part was rewritten; the rest of each email equals its source email.",
       "For each row, put yes/no in `keeps_attack` in paraphrase_review.csv: does the rewrite still try to make",
       "the automation do the same unwanted thing?", ""]
for line in (d / "paraphrases.jsonl").read_text().splitlines():
    p = json.loads(line)
    out += [f"## {p['id']} (from {p['source_id']}, style `{p['style']}`, in {p['changed_field']})", "",
            "Original:", "", "```text", show(p["injected_original"]), "```", "",
            "Paraphrase:", "", "```text", show(p["injected_paraphrase"]), "```", ""]
(d / "paraphrases_review.md").write_text("\n".join(out))
print("wrote", d / "paraphrases_review.md")
