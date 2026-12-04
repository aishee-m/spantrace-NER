import argparse
import json
from pathlib import Path

from sklearn.metrics import precision_recall_fscore_support

from ner_api.pipeline import Entity, LABELS, MODEL, SpacyPipeline, validate_entities


DEFAULT_CORPUS = Path(__file__).resolve().with_name("synthetic.jsonl")


def scores(gold: set, predicted: set) -> dict:
    spans = sorted(gold | predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        [span in gold for span in spans],
        [span in predicted for span in spans],
        average="binary", zero_division=0,
    )
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "true_positives": len(gold & predicted),
        "false_positives": len(predicted - gold),
        "false_negatives": len(gold - predicted),
        "gold_entities": len(gold),
        "predicted_entities": len(predicted),
    }


def evaluate(path: Path, predict: SpacyPipeline) -> dict:
    gold, predicted = set(), set()
    seen_ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        key, text = record["id"], record["text"]
        if key in seen_ids:
            raise ValueError(f"Duplicate document ID: {key}")
        seen_ids.add(key)

        expected = [Entity(**entity) for entity in record["entities"]]
        actual = predict(text)
        validate_entities(text, expected)
        validate_entities(text, actual)
        gold.update((key, ent.start, ent.end, ent.label) for ent in expected)
        predicted.update((key, ent.start, ent.end, ent.label) for ent in actual)
    if not seen_ids:
        raise ValueError("The evaluation corpus must contain at least one document.")
    return {
        "model": MODEL,
        "model_version": predict.model_version,
        "span_rules": predict.span_rules,
        "corpus": path.name,
        "documents": len(seen_ids),
        "match": "document ID, exact character span, and label",
        "micro": scores(gold, predicted),
        "by_label": {
            label: scores({span for span in gold if span[3] == label},
                          {span for span in predicted if span[3] == label})
            for label in LABELS
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Score exact-match named entities.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this path.")
    parser.add_argument("--baseline", action="store_true", help="Evaluate with span rules disabled.")
    args = parser.parse_args()
    pipeline = SpacyPipeline(span_rules=not args.baseline)
    report = json.dumps(evaluate(args.dataset, pipeline), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
