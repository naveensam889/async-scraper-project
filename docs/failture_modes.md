| Layer | Expected Failure Mode | Current Mitigation / Test |
| --- | --- | --- |
| Transport | HTTP 429 rate limits, timeouts, or network drops | Retry/backoff + `httpx.RequestError` guard in `fetch_data` |
| Transport | `robots.txt` disallowed or unreachable | Skip domain / log warning in `site_checker` |
| Syntax | Malformed HTML or empty Trafilatura JSON | Return `None` in `_extract_single_page` |
| Schema | Missing fields, invalid URL, or empty text | `Structure` / `ChunkItem` Pydantic validation in `validator` |
| Semantics | Empty/noisy payloads or oversized/truncated chunks | Empty-text rejection + chunk-size/token-count assertions |
| Compatibility | DB/pgvector or model/tokenizer mismatch | Lazy `get_embedding_model()` + explicit `vector(384)` schema |