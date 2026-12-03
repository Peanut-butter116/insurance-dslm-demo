"""Build an authenticated, saved-output-only review page in private Kaggle."""
import csv
from collections import Counter
from html import escape
from html.parser import HTMLParser
import json

from cloud.d2000_evaluation import temperature as t
from experiments import core

OUT = t.WORK / "test-set.html"
RECEIPT = t.WORK / "test_set_browser_receipt.json"

STYLE = """
:root{color:#172131;background:#f5f6f8;font:16px/1.5 system-ui,sans-serif;--red:#ba182a}
*{box-sizing:border-box}body{margin:0}header{background:white;border-bottom:3px solid var(--red);padding:18px max(24px,calc((100vw - 1180px)/2));font-weight:750;letter-spacing:.055em}
main{margin:28px auto;max-width:1180px;padding:0 22px 24px}h1,h2,h3{line-height:1.25}h1{margin-bottom:6px}.muted{color:#566273}a{color:#a6172a}button,input{font:inherit}
.grid{display:grid;grid-template-columns:minmax(260px,340px) 1fr;gap:18px}.panel{background:white;border:1px solid #e1e5e9;border-radius:13px;padding:19px;min-width:0}
#search{width:100%;padding:8px;border:1px solid #bfc9d4;border-radius:6px}.index{padding-left:26px;max-height:62vh;overflow:auto}.index li{margin:0 0 10px;padding:3px}.index a[aria-current]{font-weight:750}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}button{border:1px solid #cdd3dc;border-radius:7px;background:white;color:#172131;padding:6px 12px;cursor:pointer}button:disabled{opacity:.5;cursor:default}
.tags{display:flex;flex-wrap:wrap;gap:8px;margin:9px 0}.tag{border:1px solid #d4dce4;border-radius:20px;padding:3px 8px;font-size:13px}
.response,.excerpt{white-space:pre-wrap;overflow-wrap:anywhere;border-left:3px solid #9ca8b8;padding:10px 13px;background:#f8f9fb;margin:8px 0}.candidate:not([hidden])+.candidate{margin-top:24px;border-top:2px solid #e1e5e9}
.excerpt:target,.excerpt.active{border-color:var(--red);background:#fff4f3}.excerpt:focus-visible{outline:2px solid var(--red);outline-offset:1px}.unresolved{color:#8d2e1c}
details{margin:12px 0}summary{cursor:pointer}[hidden]{display:none!important}
@media(max-width:760px){.grid{grid-template-columns:1fr}.index{max-height:32vh}}
"""

JS = r"""
"use strict";
const items = Array.from(document.querySelectorAll("#question-list li"));
const panels = Array.from(document.querySelectorAll(".candidate"));
const previous = document.getElementById("previous");
const next = document.getElementById("next");
const search = document.getElementById("search");
const position = document.getElementById("position");
let current = -1;
function select(index, updateHash) {
  if (index < 0 || index >= items.length) return;
  current = index;
  panels.forEach((panel, i) => { panel.hidden = index !== i; });
  items.forEach((item, i) => {
    if (index === i) item.firstElementChild.setAttribute("aria-current", "true");
    else item.firstElementChild.removeAttribute("aria-current");
  });
  position.textContent = (index + 1) + " of " + items.length;
  previous.disabled = index === 0;
  next.disabled = index === items.length - 1;
  if (updateHash) {
    try { history.replaceState(null, "", "#" + panels[index].id); } catch (_) {}
  }
}
items.forEach((item, i) => item.firstElementChild.addEventListener("click", event => {
  event.preventDefault();
  select(i, true);
  panels[i].querySelector("h2").focus({preventScroll:true});
}));
previous.addEventListener("click", () => select(current - 1, true));
next.addEventListener("click", () => select(current + 1, true));
search.addEventListener("input", () => {
  const queries = search.value.trim().toLowerCase().split(/\s+/);
  let count = 0;
  items.forEach(item => {
    const text = (item.textContent + " " + item.dataset.search).toLowerCase();
    item.hidden = !queries.every(query => text.includes(query));
    if (!item.hidden) count++;
  });
  document.getElementById("match-count").textContent = count + " of " + items.length + " questions";
});
document.querySelectorAll(".citation").forEach(link => link.addEventListener("click", event => {
  const passage = document.getElementById(link.hash.slice(1));
  if (!passage) return;
  event.preventDefault();
  const group = passage.closest("details");
  group.open = true;
  group.querySelector(".active")?.classList.remove("active");
  passage.classList.add("active");
  passage.focus();
  passage.scrollIntoView({block:"nearest"});
}));
document.getElementById("search-controls").hidden = false;
document.getElementById("question-nav").hidden = false;
const initial = panels.findIndex(panel => "#" + panel.id === location.hash);
select(initial < 0 ? 0 : initial, false);
"""


def display_text(row):
    # Explicitly retain everything in the user-facing saved answer, including malformed citations.
    # HTML normalises CRLF and lone CR to LF. No other display change is made.
    answer = row["answer"] if row["answer"] else row["raw_answer"]
    return answer.replace("\r\n", "\n").replace("\r", "\n")


def build_records(expected):
    receipt, root, gold, contexts, tasks, baseline = t.inputs(expected)
    manifest = t.score.read(root / "evaluation/manifest.json")
    t.score.require((manifest["questions"], manifest["tasks"]) == (76, 152) and
                    manifest["tasks_sha256"] == t.score.sha(root / "evaluation/tasks.jsonl"),
                    "frozen test manifest")
    t.score.require(receipt["generation_config"]["temperature"] == 0.5 and
                    receipt["generation_config"]["do_sample"], "selected baseline")
    metrics, status, _ = t.metrics(baseline, gold, contexts)
    t.score.require(metrics == t.BASE_EXPECTED and Counter(status.values()) == {"answer": 63, "refusal": 13},
                    "answer/refusal and citation reconciliation")
    [ledger] = t.score.INPUT.rglob("paired_baseline.csv")
    with ledger.open(newline="") as stream:
        grades = {row["question_id"]: row for row in csv.DictReader(stream)}
    t.score.require(set(grades) == set(gold), "audit ID join for verification only")
    records = []
    for qid in sorted(tasks):
        sample = gold[qid]
        text = display_text(baseline[qid])
        chunks = contexts[qid]["chunks"]
        hits = list(core.common.CITATION_RE.finditer(text))
        citations = []
        for citation in hits:
            matches = [i for i, chunk in enumerate(chunks, 1)
                       if core.rag.verify_citations(citation.group(), [chunk])["n_supported"]]
            cited_page = int(citation.group(4))
            matches.sort(key=lambda n: abs(int(chunks[n - 1]["meta"]["page"]) - cited_page))
            citations.append({"start": citation.start(), "end": citation.end(), "text": citation.group(),
                              "matches": matches})
        records.append({"qid": qid, "question": sample["question"], "answerable": sample["answerable"],
                        "behaviour": status[qid], "text": text, "parsed": status[qid] == "refusal" or bool(hits),
                        "passages": chunks, "citations": citations,
                        "verified_support_for_browser_test": grades[qid]["t05_correctness"] == "fully_correct"
                        and grades[qid]["t05_support"] == "fully_supported"})
    t.score.require(sum(sum(bool(c["matches"]) for c in r["citations"]) for r in records) == 85,
                    "resolved citation mappings")
    return records


def render(records, *, full=True):
    navigation, panels = [], []
    for i, r in enumerate(records, 1):
        card = f"question-{i}"
        answerability = "Answerable" if r["answerable"] else "Unanswerable"
        behaviour = "Answered" if r["behaviour"] == "answer" else "Refused"
        flag = "false refusal" if r["answerable"] and r["behaviour"] == "refusal" else ""
        if not r["parsed"]:
            flag += " parse failure"
        navigation.append(f'<li data-search="{escape(r["qid"])} {answerability} {behaviour} {flag}"><a href="#{card}">'
                          f'{escape(r["qid"])} · {escape(r["question"])}</a></li>')
        response, start = [], 0
        for citation in r["citations"] if r["parsed"] else []:
            response.append(escape(r["text"][start:citation["start"]]))
            content = escape(citation["text"])
            if citation["matches"]:
                link = f'{card}-evidence-{citation["matches"][0]}'
                response.append(f'<a class="citation" href="#{link}">{content}</a>')
            else:
                response.append(f'<span class="unresolved" title="Cited passage unavailable">{content}</span>')
            start = citation["end"]
        response.append(escape(r["text"][start:]))
        notes = []
        if not r["parsed"]:
            notes.append("Citation parsing failed. The saved response is shown as plain text.")
        unmatched = sum(not c["matches"] for c in r["citations"])
        if unmatched:
            notes.append(f"{unmatched} cited passage(s) could not be matched to the supplied evidence.")
        multiple = sum(len(c["matches"]) > 1 for c in r["citations"])
        if multiple:
            notes.append("Some citations match multiple extracts. The link opens the closest page. All supplied extracts are shown below.")
        evidence = []
        for n, chunk in enumerate(r["passages"], 1):
            meta = chunk["meta"]
            label = " · ".join(str(v) for v in (meta.get("insurer"), meta.get("doc_title") or meta.get("doc_short"),
                                               meta.get("section_title") or meta.get("section_id"),
                                               f'p. {meta["page"]}' if meta.get("page") else "") if v)
            evidence.append(f'<div class="excerpt" tabindex="-1" id="{card}-evidence-{n}">'
                            f'<strong>Extract {n} · {escape(label)}</strong><br>{escape(chunk["text"])}</div>')
        note_html = "".join(f'<p class="muted">{escape(note)}</p>' for note in notes)
        evidence_html = "".join(evidence) or '<p>No supplied evidence is available.</p>'
        verified = str(r.get("verified_support_for_browser_test", False)).lower()
        panels.append(f'<section class="candidate" id="{card}" data-qid="{escape(r["qid"])}" '
                      f'data-audit-supported="{verified}">'
                      f'<p class="muted">{i} of {len(records)} · {escape(r["qid"])}</p>'
                      f'<h2 tabindex="-1">{escape(r["question"])}</h2>'
                      f'<div class="tags"><span class="tag">Benchmark: {answerability}</span>'
                      f'<span class="tag">Model: {behaviour}</span></div>'
                      '<h3>Saved response</h3><div class="response">' + "".join(response) + '</div>' + note_html +
                      f'<details><summary>Supplied policy evidence ({len(evidence)})</summary>{evidence_html}</details></section>')
    inner = f"""<style>{STYLE}</style>
<header>TECH MAHINDRA | MAKERS LAB</header><main>
<h1>Test set ({len(records)})</h1><p>Saved D2000 responses · temperature 0.5</p>
<p class="muted">Private review of the original Ministral-3B SFT + RAG run before Qwen. A citation link identifies an extract by document, section and page. It does not verify the underlying claim.</p>
<div class="grid"><aside class="panel">
<div id="search-controls" hidden><label for="search">Search questions or benchmark status</label>
<input id="search" type="search" placeholder="Search wording, ID, or status"><p id="match-count" role="status">{len(records)} questions</p></div>
<ol id="question-list" class="index">{''.join(navigation)}</ol></aside>
<div class="panel"><nav id="question-nav" hidden aria-label="Question navigation">
<button id="previous" type="button">Previous</button><span id="position" role="status"></span>
<button id="next" type="button">Next</button></nav>{''.join(panels)}</div></div></main><script>{JS}</script>"""
    if not full:
        return inner
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Tech Mahindra | Private test set (76)</title>' + inner + '</html>'


class ReadBack(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors = []
        self.responses = {}
        self.qid = None
        self.active = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("href", "").startswith("#question-") and "class" not in attrs:
            self.anchors.append(attrs["href"])
        if tag == "section" and attrs.get("class") == "candidate":
            self.qid = attrs["data-qid"]
        if tag == "div" and attrs.get("class") == "response":
            if self.qid in self.responses:
                raise ValueError("Duplicate rendered response")
            self.active = True
            self.responses[self.qid] = ""

    def handle_endtag(self, tag):
        if tag == "div" and self.active:
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.responses[self.qid] += data


def build(expected):
    records = build_records(expected)
    html = render(records)
    reader = ReadBack()
    reader.feed(html)
    t.score.require(reader.anchors == [f"#question-{i}" for i in range(1, 77)] and
                    reader.responses == {r["qid"]: r["text"] for r in records}, "76 actionable links and saved text")
    OUT.write_text(html)
    core.write_json(OUT.with_name("citation-map.json"), {
        r["qid"]: [{"citation": c["text"], "matching_extracts": c["matches"],
                    "matching_chunk_ids": [r["passages"][i - 1]["id"] for i in c["matches"]]}
                   for c in r["citations"]] for r in records
    })
    counts = Counter((r["answerable"], r["behaviour"]) for r in records)
    core.write_json(RECEIPT, {"status": "verified", "questions": len(records), "responses_matched": len(reader.responses),
        "answerable": 67, "unanswerable": 9, "substantive_answers": 63, "refusals": 13,
        "false_refusals": counts[True, "refusal"], "unanswerable_answers": counts[False, "answer"],
        "parse_fallbacks": sum(not r["parsed"] for r in records), "citations": 91, "citations_resolved": 85,
        "file": OUT.name})
    return html
