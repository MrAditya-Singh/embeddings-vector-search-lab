const searchForm = document.querySelector("#search-form");
const documentForm = document.querySelector("#document-form");
const searchButton = document.querySelector("#search-button");
const addButton = document.querySelector("#add-button");
const results = document.querySelector("#results");
const searchError = document.querySelector("#search-error");
const documentError = document.querySelector("#document-error");

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function requestJson(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request could not be completed.");
  return data;
}

function renderResults(data) {
  results.replaceChildren();
  if (!data.results.length) {
    results.append(element("div", "empty-state", "No matches in this embedding space yet. Add a document and try again."));
    return;
  }
  for (const [index, result] of data.results.entries()) {
    const article = element("article", "match-card");
    const heading = element("div", "match-heading");
    heading.append(
      element("span", "match-rank", `0${index + 1}`),
      element("h3", "", result.title),
      element("span", "score-badge", `${(result.score * 100).toFixed(1)}%`)
    );
    article.append(heading, element("p", "match-content", result.content));
    article.append(element("span", "match-caption", "COSINE SIMILARITY · HIGHER IS CLOSER"));
    results.append(article);
  }
}

function renderDocuments(documents) {
  const list = document.querySelector("#document-list");
  list.replaceChildren();
  document.querySelector("#collection-total").textContent =
    `${documents.length} ${documents.length === 1 ? "NOTE" : "NOTES"}`;
  if (!documents.length) {
    list.append(element("p", "collection-empty", "No documents yet. Add your first note above."));
    return;
  }
  for (const document of documents) {
    const card = element("article", "document-card");
    const top = element("div", "document-top");
    top.append(
      element("span", "document-icon", "DOC"),
      element("button", "delete-button", "Remove")
    );
    const removeButton = top.querySelector("button");
    removeButton.type = "button";
    removeButton.setAttribute("aria-label", `Remove ${document.title}`);
    removeButton.addEventListener("click", async () => {
      removeButton.disabled = true;
      try {
        await requestJson(`/api/documents/${encodeURIComponent(document.id)}`, { method: "DELETE" });
        await refreshDocuments();
      } catch (error) {
        removeButton.disabled = false;
        window.alert(error.message);
      }
    });
    card.append(top, element("h3", "", document.title), element("p", "", document.preview));
    list.append(card);
  }
}

async function refreshDocuments() {
  const data = await requestJson("/api/documents");
  renderDocuments(data.documents);
  return data;
}

searchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  searchError.hidden = true;
  searchButton.disabled = true;
  searchButton.textContent = "Searching...";
  try {
    const data = await requestJson("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: document.querySelector("#query").value,
        top_k: Number(document.querySelector("#top-k").value),
      }),
    });
    renderResults(data);
  } catch (error) {
    searchError.textContent = error.message;
    searchError.hidden = false;
  } finally {
    searchButton.disabled = false;
    searchButton.innerHTML = 'Search <span aria-hidden="true">→</span>';
  }
});

documentForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  documentError.hidden = true;
  addButton.disabled = true;
  addButton.textContent = "Embedding...";
  try {
    const fields = new FormData(documentForm);
    await requestJson("/api/documents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: fields.get("title"), content: fields.get("content") }),
    });
    documentForm.reset();
    await refreshDocuments();
  } catch (error) {
    documentError.textContent = error.message;
    documentError.hidden = false;
  } finally {
    addButton.disabled = false;
    addButton.innerHTML = 'Create embedding <span aria-hidden="true">↗</span>';
  }
});

async function initialize() {
  try {
    const [health] = await Promise.all([
      requestJson("/api/health"),
      refreshDocuments(),
    ]);
    document.querySelector("#provider-name").textContent = health.provider;
    document.querySelector("#index-count").textContent =
      `${health.indexed_documents} VECTORS INDEXED`;
  } catch (error) {
    document.querySelector("#provider-name").textContent = "Unavailable";
    searchError.textContent = error.message;
    searchError.hidden = false;
  }
}

initialize();
