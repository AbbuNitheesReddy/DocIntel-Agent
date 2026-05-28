import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def api_get(path: str):
    return requests.get(f"{API_BASE_URL}{path}", timeout=30)


def api_post(path: str, payload: dict | None = None, files=None):
    url = f"{API_BASE_URL}{path}"
    if files:
        return requests.post(url, files=files, timeout=120)
    return requests.post(url, json=payload or {}, timeout=300)


st.set_page_config(page_title="DocIntel Agent", page_icon="📚", layout="wide")
st.title("DocIntel Agent")
st.caption("Production agentic research assistant — fully open-source LLM powered")

if "session_id" not in st.session_state:
    try:
        response = api_post("/sessions")
        st.session_state.session_id = response.json()["session_id"]
    except requests.RequestException:
        st.session_state.session_id = None

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.subheader("System")
    try:
        health = api_get("/health").json()
        st.write(f"LLM: `{health.get('llm_model', 'N/A')}`")
        st.write(f"Docs indexed: {health.get('documents_indexed', 0)}")
    except requests.RequestException:
        st.warning("Backend unavailable.")

    st.divider()
    st.subheader("Upload PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded and st.button("Index PDF"):
        with st.spinner("Indexing..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
                result = api_post("/documents/upload", files=files)
                result.raise_for_status()
                st.success(result.json()["message"])
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.subheader("Knowledge Sources")
    scrape_tab = st.radio(
        "Scrape mode",
        [
            "Multi-source search",
            "Single URL",
            "Crawl website",
            "Batch URLs",
            "Wikipedia only",
        ],
    )

    if scrape_tab == "Single URL":
        scrape_url_input = st.text_input("URL to scrape")
        if st.button("Scrape URL") and scrape_url_input:
            with st.spinner("Scraping..."):
                try:
                    result = api_post("/documents/scrape", {"url": scrape_url_input})
                    result.raise_for_status()
                    data = result.json()
                    st.success(data["message"])
                    for r in data["results"]:
                        st.write(f"- {r['title']} ({r['word_count']} words, {r['chunk_count']} chunks)")
                except requests.RequestException as exc:
                    st.error(f"Scrape failed: {exc}")

    elif scrape_tab == "Crawl website":
        crawl_url = st.text_input("Website base URL")
        max_pages = st.slider("Max pages", 1, 50, 10)
        if st.button("Crawl site") and crawl_url:
            with st.spinner(f"Crawling up to {max_pages} pages..."):
                try:
                    result = api_post(
                        "/documents/scrape/website",
                        {"base_url": crawl_url, "max_pages": max_pages},
                    )
                    result.raise_for_status()
                    data = result.json()
                    st.success(data["message"])
                    for r in data["results"]:
                        st.write(f"- {r['title']} ({r['chunk_count']} chunks)")
                except requests.RequestException as exc:
                    st.error(f"Crawl failed: {exc}")

    elif scrape_tab == "Batch URLs":
        batch_urls_input = st.text_area("URLs (one per line)")
        if st.button("Scrape all") and batch_urls_input.strip():
            urls = [u.strip() for u in batch_urls_input.strip().split("\n") if u.strip()]
            with st.spinner(f"Scraping {len(urls)} URLs..."):
                try:
                    result = api_post("/documents/scrape/batch", {"urls": urls})
                    result.raise_for_status()
                    data = result.json()
                    st.success(data["message"])
                    for r in data["results"]:
                        st.write(f"- {r['title']} ({r['chunk_count']} chunks)")
                except requests.RequestException as exc:
                    st.error(f"Batch scrape failed: {exc}")

    elif scrape_tab == "Wikipedia only":
        wiki_query = st.text_input("Search Wikipedia for a topic")
        wiki_max = st.slider("Max Wikipedia pages", 1, 10, 3)
        if st.button("Search Wikipedia") and wiki_query.strip():
            with st.spinner(f"Searching Wikipedia for '{wiki_query}'..."):
                try:
                    result = api_post(
                        "/documents/scrape/wikipedia",
                        {"query": wiki_query, "max_pages": wiki_max},
                    )
                    result.raise_for_status()
                    data = result.json()
                    st.success(data["message"])
                    for r in data["results"]:
                        st.write(f"- {r['title']} ({r['word_count']} words, {r['chunk_count']} chunks)")
                except requests.RequestException as exc:
                    st.error(f"Wikipedia search failed: {exc}")

    else:  # Multi-source search
        try:
            sources_data = api_get("/sources").json()
            available = [s["name"] for s in sources_data.get("sources", []) if s.get("available", True)]
        except requests.RequestException:
            available = ["wikipedia", "arxiv", "github", "stackoverflow", "geeksforgeeks"]

        ms_query = st.text_input("Search query")
        ms_sources = st.multiselect(
            "Sources (leave empty to use all)",
            available,
            default=[],
        )
        ms_max = st.slider("Max per source", 1, 5, 2)
        if st.button("Search sources") and ms_query.strip():
            with st.spinner(f"Searching across sources..."):
                try:
                    payload = {"query": ms_query, "max_per_source": ms_max}
                    if ms_sources:
                        payload["sources"] = ms_sources
                    result = api_post("/documents/scrape/sources", payload)
                    result.raise_for_status()
                    data = result.json()
                    st.success(data["message"])
                    for r in data["results"]:
                        st.write(
                            f"- **[{r.get('source','?')}]** {r['title']} ({r['word_count']} words, {r['chunk_count']} chunks)"
                        )
                except requests.RequestException as exc:
                    st.error(f"Multi-source search failed: {exc}")

    st.divider()
    st.subheader("Indexed Documents")
    try:
        docs = api_get("/documents").json()
        for doc in docs:
            st.write(f"- {doc['filename']} ({doc['chunk_count']} chunks)")
    except requests.RequestException:
        pass

    mode = st.radio("Query mode", ["agent", "rag"], index=0)

# ── Main area ───────────────────────────────────────────────
question = st.text_area("Ask your research question")
if st.button("Run query", type="primary") and question.strip():
    payload = {
        "question": question,
        "session_id": st.session_state.session_id,
        "mode": mode,
    }
    with st.spinner("Agent working..."):
        try:
            response = api_post("/agent/query", payload)
            response.raise_for_status()
            data = response.json()
            st.session_state.session_id = data["session_id"]

            st.subheader("Answer")
            st.write(data["answer"])

            if data.get("sources"):
                st.subheader("Sources")
                for source in data["sources"]:
                    page = source.get("page")
                    label = source.get("source", "unknown")
                    st.markdown(
                        f"- **{label}**"
                        + (f" (page {page})" if page is not None else "")
                    )
                    st.caption(source.get("excerpt", ""))

            st.caption(f"Mode: {data['mode']} | Iterations: {data['iterations']}")
        except requests.RequestException as exc:
            st.error(f"Query failed: {exc}")
