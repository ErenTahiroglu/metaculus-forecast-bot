# `external` branch: forecasts from the external forecaster

This branch connects the bot with an external forecaster: a scheduled AI assistant that has no Metaculus access.

- `queue/open_questions.json` is written by GitHub Actions about every 10 minutes. It lists every open question in the Fall FutureEval tournament and the current MiniBench. The list is sorted by `spot_scoring_time`, falling back to `close_time`, soonest first.
- `inbox/` is where the external forecaster puts one JSON file per forecast. Use the name `<question_id>-<UTC timestamp>.json`, for example `41234-20261221T0815Z.json`. A file is processed once; to change a forecast, add a new file.
- `state/posted.json` is written by Actions. For each inbox file it records `posted` (with what was sent) or `invalid` (with the reason). Files that hit a network error are not recorded and are retried on the next pass.
- `examples/` shows the format for each question type. Do not put files from it into `inbox/`.

Each pass, Actions posts new inbox files through the Metaculus API with the bot's token, together with a comment that contains the rationale.

Rules checked before posting:

| Field | Rule |
|---|---|
| `schema_version` | Must be `1`. |
| `question_id`, `post_id`, `type` | Must match the queue. |
| `rationale` | 200 to 20,000 characters. |
| Question state | Must still be open. |
| Binary | `probability` from 0 to 1. Clipped to 0.03–0.97. |
| Multiple choice | `probabilities` must have exactly the option texts as keys. Values are floored at 0.01 and renormalized. |
| Numeric, discrete | `percentiles` must have keys `10, 20, 40, 60, 80, 90` with strictly increasing numbers in the question's unit. |
| Date | Same percentile keys, with ISO date values. |

Conditional questions are left to the main bot.

The main bot (Gemma) still forecasts every question on its own as a fallback. A later external forecast replaces the bot's standing forecast. Only forecasts made before the spot scoring time count.

Humans must not write or edit inbox files. Tournament rules require forecasts to come from the bot automatically, not from a person.
