"use strict";

const element = id => document.getElementById(id);
const select = element("preset");
const question = element("question");
const output = element("output");
const status = element("status");
const button = element("generate");
let examples = [];

function node(tag, content, className) {
  const item = document.createElement(tag);
  if (content) item.textContent = content;
  if (className) item.className = className;
  return item;
}

function showStatus(label, message) {
  status.textContent = label;
  output.replaceChildren(node("p", message, "muted"));
}

function chooseExample() {
  question.value = examples[select.selectedIndex].question;
  showStatus("Ready", "Choose Show saved answer to inspect the answer and its evidence.");
}

function normalise(text) {
  return text.trim().toLowerCase().replace(/\s+/g, " ");
}

function displayExample(example) {
  status.textContent = example.outcome === "answer" ? "Saved answer" : "Saved refusal";
  const answer = node("p", example.answer, "answer");
  const evidence = node("section", "", "evidence");
  evidence.append(node("h3", "Policy evidence", "eyebrow"));
  if (!example.passages.length) {
    evidence.append(node("p", "No applicable policy passage is available in the saved material.", "muted"));
  }
  example.passages.forEach((passage, index) => {
    const id = `passage-${index + 1}`;
    const citation = node("a", `[${index + 1}]`, "citation");
    citation.href = `#${id}`;
    citation.setAttribute("aria-label", `Inspect passage ${index + 1} from ${passage.publisher}`);
    answer.append(" ", citation);
    const article = node("article");
    article.id = id;
    article.tabIndex = -1;
    const locator = [passage.section, passage.page ? `p. ${passage.page}` : ""].filter(Boolean).join(" · ");
    article.append(node("strong", `${passage.publisher} · ${passage.document}`));
    if (locator) article.append(node("div", locator, "hint"));
    article.append(node("blockquote", `Public source summary: ${passage.summary}`));
    const link = node("a", "Read original wording on the insurer’s website", "source-link");
    link.href = passage.url;
    link.rel = "noopener noreferrer";
    link.target = "_blank";
    article.append(link);
    evidence.append(article);
    citation.addEventListener("click", () => {
      evidence.querySelector(".active")?.classList.remove("active");
      article.classList.add("active");
      article.focus({preventScroll: true});
    });
  });
  output.replaceChildren(node("h3", "Saved example", "eyebrow"), answer, evidence);
}

element("question-form").addEventListener("submit", event => {
  event.preventDefault();
  const text = normalise(question.value);
  const index = examples.findIndex(example => normalise(example.question) === text);
  if (index === -1) {
    showStatus("No saved answer", text
      ? "No saved answer matches this question. Choose a saved example to continue."
      : "Enter a saved question or choose an example.");
    return;
  }
  select.selectedIndex = index;
  displayExample(examples[index]);
});

select.addEventListener("change", chooseExample);
question.addEventListener("input", () => showStatus("Ready", "Choose Show saved answer to check for an exact match."));

async function load() {
  try {
    const response = await fetch("./public-examples.json?v=2");
    if (!response.ok) throw new Error("Examples unavailable");
    const bundle = await response.json();
    if (bundle.schema_version !== 1 || bundle.kind !== "prepared_public_examples" ||
        !Array.isArray(bundle.examples) || !bundle.examples.length ||
        bundle.examples.some(example => !example.question || !example.answer || !example.title ||
          !["answer", "insufficient_evidence"].includes(example.outcome) ||
          !Array.isArray(example.passages) || example.passages.some(passage =>
            !passage.publisher || !passage.document || !passage.summary || !/^https:\/\//.test(passage.url)))) {
      throw new Error("Invalid examples");
    }
    examples = bundle.examples;
    select.replaceChildren(...examples.map(example => node("option", example.title)));
    select.disabled = question.disabled = button.disabled = false;
    chooseExample();
  } catch {
    showStatus("Examples unavailable", "The saved examples could not be loaded. Reload this page or see the user manual.");
  }
}

load();
