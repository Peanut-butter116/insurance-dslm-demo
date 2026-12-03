from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
import json


class Collection(HTMLParser):
    def __init__(self):
        super().__init__()
        self.entries = []
        self.entry = None
        self.field = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "details":
            self.entry = {"id": attrs["id"], "status": "", "response": ""}
        if self.entry is not None and tag == "p":
            self.field = "response" if attrs.get("class") == "response" else "status"

    def handle_endtag(self, tag):
        if tag == "details":
            self.entries.append(self.entry)
            self.entry = None
        if tag == "p":
            self.field = None

    def handle_data(self, data):
        if self.entry is not None and self.field is not None:
            self.entry[self.field] += data


def test_public_replay_has_76_original_outputs_and_separate_examples():
    docs = Path(__file__).resolve().parents[1] / "docs"
    page = Collection()
    page.feed((docs / "test-set.html").read_text(encoding="utf-8"))
    assert len(page.entries) == len({row["id"] for row in page.entries}) == 76
    assert all(row["response"].strip() for row in page.entries)
    assert Counter(row["status"].split(" · Model: ")[0] for row in page.entries) == {
        "Benchmark: Answerable": 67, "Benchmark: Unanswerable": 9,
    }
    assert Counter(row["status"].split(" · Model: ")[1] for row in page.entries) == {
        "Answered": 63, "Refused": 13,
    }
    assert len(json.loads((docs / "public-examples.json").read_text())["examples"]) == 10
