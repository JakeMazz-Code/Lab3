# AI Usage Log

## Prompting Overview

- **Codex (this agent)**: used to design and implement the entire ETL stack,
  DeepSeek integration, documentation, and simulation logic. Prompts centred on
  the assignment specification and style guide.
- **DeepSeek**: invoked programmatically via `deepseek_enrichment.py`.
  Prompts are described in `DEEPSEEK_USAGE.md`.

## Attribution

- **Human-authored**: repository structure, function contracts, Pydantic
  validation logic, HTTP retries, scraping routines, documentation, and
  simulation heuristics were written manually during this session.
- **AI-generated**: no external AI-written code snippets were pasted directly
  into the repository. All logic was composed and reviewed within this
  interaction.

## Issues and Fixes

- Hand-tuned fallbacks ensure pipeline continuity when the DeepSeek API key is
  absent or responses are malformed.
- Strict line-length, docstring, and naming requirements were enforced during
  editing to satisfy the provided style guide.

## Performance Considerations

- The enrichment batch size and retries balance throughput with rate-limit
  safety.
- Parquet persistence is attempted first for downstream analytics; CSV backup
  ensures compatibility when `pyarrow` is unavailable.
