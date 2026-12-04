# SpanTrace NER

**Turn English text into named entities a downstream application can use.** SpanTrace is a Flask API demo that returns a label and exact character offsets for every detected mention, across 14 supported categories.

![SpanTrace extracts five mentions from a sample request. One response entry labels Maya Chen as PERSON with characters 11 through 19.](docs/images/entity-extraction.png)

## Try it locally

Use 64-bit Python 3.9–3.12. The requirements file installs the English spaCy model alongside the Python dependencies.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m ner_api
```

In another terminal, submit the included synthetic example.

```sh
curl -sS -H "Content-Type: application/json" --data-binary "@examples/request.json" http://127.0.0.1:5000/v1/entities
```

Use `curl.exe` in Windows PowerShell. To exercise the validation response, run the same command with `examples/invalid-request.json`.

## How extraction works

```mermaid
flowchart LR
    A[JSON text] --> B[Flask input validation]
    B --> C[NLTK sentence spans]
    C --> D[spaCy entity predictions]
    D --> I[Complete explicit money and time spans]
    I --> E[Validate labels and offsets]
    E --> F[JSON entities]
    G[Synthetic annotations] --> H[scikit-learn exact-span evaluation]
    E --> H
```

NLTK splits the text into sentences while retaining their original positions. spaCy predicts entities within each slice. SpanTrace adds the original sentence offsets back and filters predictions to the 14 supported labels. Two rules recover explicit dollar amounts and 12-hour clock times or complete partial matches such as 250 inside $250. The rules preserve broader spans and conflicting model labels. The API then validates every entity against the source string. [spaCy English model](https://spacy.io/models/en#en_core_web_sm) · [NLTK sentence tokenizer](https://www.nltk.org/api/nltk.tokenize.punkt.html)

| Entity group | Labels |
| --- | --- |
| People, organisations, and groups | `PERSON`, `ORG`, `NORP` |
| Places and facilities | `GPE`, `LOC`, `FAC` |
| Products, events, titles, and languages | `PRODUCT`, `EVENT`, `WORK_OF_ART`, `LANGUAGE` |
| Dates, times, and values | `DATE`, `TIME`, `MONEY`, `PERCENT` |

## API contract

| Method and path | What it returns |
| --- | --- |
| `POST /v1/entities` | Extracts entities from a JSON object with one non-blank `text` field. |
| `POST /ner_extract` | Alias for the extraction endpoint. |
| `GET /health` | Returns service status and the number of supported labels. |

A successful response includes `request_id`, `count`, and `entities`. Each entity carries `text`, `label`, `start`, and `end`. Offsets are zero-based Python Unicode character positions, with an exclusive `end`. An input with no recognized entities returns `200` and an empty list.

| Status | Meaning |
| --- | --- |
| `400` | JSON shape or text is invalid. |
| `413` | The request exceeds 64 KiB or text exceeds 10,000 characters. |
| `415` | Request content type is unsupported. |
| `500` | Prediction or response validation failed. |

Failure responses include a request ID and a structured error. Application logs use the same ID to correlate events and capture status, elapsed time, error code, and aggregate counts as applicable. Submitted text and extracted values are excluded from those logs.

[Example response](examples/response.json) · [Validation failure](examples/invalid-response.json) · [Log events](examples/log-events.jsonl)

## Reproduce the evaluation

```sh
python -m evaluation --output examples/benchmark.json
python -m evaluation --dataset evaluation/confirmation.jsonl --output examples/benchmark-confirmation.json
python -m unittest discover -s tests -v
```

The [synthetic corpus](evaluation/synthetic.jsonl) contains manually annotated examples spanning all 14 labels. A prediction counts as correct only when its document, start offset, end offset, and label match. The [evaluation report](examples/benchmark.json) includes micro-averaged precision, recall, and F1, plus results by label. The corpus is small and intended to demonstrate the scoring method. [scikit-learn metrics](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)

| Synthetic set | Configuration | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Original · 24 documents, 54 mentions | Baseline | 71.43% | 64.81% | 67.96% |
| Original · 24 documents, 54 mentions | With span rules | **76.00%** | **70.37%** | **73.08%** |
| Confirmation · 16 documents, 41 mentions | Baseline | 65.79% | 60.98% | 63.29% |
| Confirmation · 16 documents, 41 mentions | With span rules | **67.50%** | **65.85%** | **66.67%** |

Add `--baseline` to either evaluation command to disable the rules. The rules improved both metrics on these two synthetic sets. Product names remain a weakness in the per-label results. [Original report](examples/benchmark.json) · [Confirmation report](examples/benchmark-confirmation.json)

## Repository layout

| Path | Contents |
| --- | --- |
| [`ner_api/`](ner_api/) | Flask endpoints, NER pipeline, response validation, and logging |
| [`evaluation/`](evaluation/) | Synthetic annotations and exact-match evaluator |
| [`examples/`](examples/) | Sample inputs, API outputs, log events, and benchmark |
| [`tests/`](tests/) | API, logging, Unicode-offset, and metric regressions |
| [`docs/images/`](docs/images/) | Annotated example for the README |

SpanTrace runs a pretrained English pipeline. Accuracy depends on the input domain, especially for product names and creative works.
