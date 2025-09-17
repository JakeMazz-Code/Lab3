# DeepSeek Usage Notes

## Prompts and Rationale

- **System prompt**: positions the model as a maritime risk analyst producing
  strict JSON for convoy simulations. It emphasises schema compliance, the use
  of `null` when uncertain, and bans extra keys. This keeps responses parseable
  under tight validation.
- **User incident prompt**: enumerates each incident text and re-states the
  schema fields (category, severity, risk score, actors, weapon class,
  geo-quality, summary, where guess, needs-review). The prompt instructs the
  model to respond with JSON only, enabling deterministic parsing.
- **Fix-up prompt**: when JSON fails validation, a follow-up call includes the
  invalid payload and mandates returning corrected JSON with the same number of
  incidents. This often recovers well-structured output after minor format
  drift.

## Effective Enrichment Strategies

- **Category normalisation**: the model collapses narratives into a concise set
  of categories (`missile`, `drone`, `piracy`, `intel`, `other`), which drives
  downstream aggregation and brief generation.
- **Quantitative scoring**: `severity_0_5` and `risk_score` outputs feed the
  Monte Carlo simulation, ensuring ETA and damage adjustments align with threat
  posture.
- **Actor extraction**: structured `actors` lists accelerate attribution work
  and support follow-on intelligence tasks.
- **Geo quality flag**: the `geo_quality` enum guides analysts on whether
  additional geolocation work is needed before deployment.

## Challenges and Mitigations

- **JSON drift**: occasional misformatted arrays are handled by a retry path
  with the fix-up prompt; residual failures fall back to deterministic
  heuristics and set `needs_review=True`.
- **Latency spikes**: tenacity-based retries and conservative batch size (20)
  minimise the blast radius of transient network hiccups.
- **Schema gaps**: Pydantic validators clamp scores and coerce enums, keeping
  downstream math stable even when the model provides edge-case values.

## Creative Applications

- Adaptive risk scores enable quick red-teaming of alternative convoy speeds
  or escort policies.
- Actor tagging paired with geography allows analysts to map threat zones and
  support dynamic re-routing.
- The `summary_one_line` output feeds briefing decks and radio check-ins with a
  consistent voice tailored to operations staff.
