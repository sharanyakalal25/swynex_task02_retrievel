[README.md](https://github.com/user-attachments/files/36895266/README.md)
# Task 02: Build Retrieval Pipeline

## Tools & Setup
- Pure Python 3 standard library (no external packages, API keys, or credentials required).
- Run command: `python retrieval_pipeline.py`

## Workflow (Input to Output)
1. Loads the synthetic practice dataset `practice-data (1).csv` (24 records, 5 fields).
2. Tokenizes `section`, `text`, and `question` and builds a TF-IDF vector index.
3. Retrieves the top-k relevant excerpts using cosine similarity.
4. Applies guardrails for empty input (`T02`) and privacy abstention (`T03`).
5. Writes `retrieval_output.json` and `validation_results.csv`.

## Validation Results
- **T01 (Normal input):** PASS -> `OK`
- **T02 (Missing or empty input):** PASS -> `ERROR_EMPTY_INPUT`
- **T03 (Constraint violation):** PASS -> `ABSTAIN_PRIVACY_CONSTRAINT`

## Assumptions & Limitations
- All data is synthetic practice data; no real student, customer, or confidential records are included.
- TF-IDF uses keyword overlap rather than semantic embeddings.
```[cite: 1, 3, 4, 17]
