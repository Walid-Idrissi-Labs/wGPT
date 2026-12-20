"""Write docs/data.js: the real numbers the page shows for every part that is built.

Run it with:  uv run python export.py   (after prepare.py)
"""

import json

from prepare import DATA, stories

REPO = "https://github.com/Walid-Idrissi-Labs/wGPT/blob/main/"

report = json.loads((DATA / "report.json").read_text())["train"]
alphabet = sorted(report["counts"].items(), key=lambda pair: -pair[1])     # most common first
assert sum(count for _, count in alphabet) == report["characters"]       # the counts and the total agree
sample = next(story.strip() for story in stories(DATA / "valid.txt") if len(story) < 600)

page = {
    "text": {
        "code": REPO + "prepare.py",
        "facts": [
            ["stories", f"{report['kept']:,}"],
            ["characters", f"{report['characters']:,}"],
            ["distinct characters", str(len(alphabet))],
            ["stories dropped while cleaning", str(report["dropped"])],
        ],
        "alphabet": alphabet,
        "sample": sample,
    },
}

with open("docs/data.js", "w") as out:
    out.write("// Written by export.py from the real data. Do not edit by hand.\n")
    out.write("const DATA = " + json.dumps(page, indent=1) + ";\n")
print("wrote docs/data.js for:", ", ".join(page))
