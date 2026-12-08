# Gateway document extraction — 2026-10-19

Adds automatic PDF/DOCX/XLSX/XLS/CSV/text handling to `rag-proxy` (works with
`rag_enabled=false`). Scanned PDFs are rendered to page images; extracted text is
truncated to the remaining 256K budget (head 70% + tail 30%).

Files here are the exact versions deployed/tested:

- `doc_extract.py` — new module (format detection, extraction, rendering, budget)
- `test_doc_extract.py` — 12 unit tests (no GPU)
- `rag_proxy.py` — proxy with document preprocessing wired before the no-RAG branch
- `config.json` — includes the `documents` section (`enabled=true`, `allow_urls=false`)
- `rag_proxy-and-README.patch` — diff of tracked files vs. git HEAD

Rollback: set `documents.enabled=false` in `config.json` and restart `rag-proxy`,
or restore the previous `rag_proxy.py`. No engine restart is involved.

Report: `docs/reports/DOCUMENT-GATEWAY-EXTRACT-2026-10-19.md`.
