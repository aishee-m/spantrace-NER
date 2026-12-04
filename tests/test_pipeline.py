import unittest

from evaluation.__main__ import scores
from ner_api.pipeline import (
    Entity, LABELS, SpacyPipeline, complete_structured_spans, validate_entities,
)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predict = SpacyPipeline()

    def test_offsets_survive_sentence_boundaries_and_unicode(self):
        text = "Café hours are posted.  Microsoft opened an office in Paris."
        entities = self.predict(text)
        validate_entities(text, entities)
        self.assertIn(Entity("Microsoft", "ORG", text.index("Microsoft"), text.index("Microsoft") + 9), entities)
        self.assertIn(Entity("Paris", "GPE", text.index("Paris"), text.index("Paris") + 5), entities)

    def test_supported_taxonomy_matches_model(self):
        self.assertEqual(len(LABELS), 14)
        self.assertTrue(set(LABELS).issubset(self.predict.nlp.get_pipe("ner").labels))
        self.assertEqual(self.predict("plain unstructured text"), [])

    def test_recovers_explicit_structured_entities_and_preserves_conflicts(self):
        text = "Pay $1,250.50 at 7:25 PM or by 8 pm tomorrow."
        model = [Entity("1,250.50", "MONEY", 5, 13),
                 Entity("8 pm tomorrow", "TIME", 31, 44)]
        validate_entities(text, model)
        recovered = complete_structured_spans(text, model)
        validate_entities(text, recovered)
        self.assertEqual([entity.text for entity in recovered],
                         ["$1,250.50", "7:25 PM", "8 pm tomorrow"])
        self.assertEqual(complete_structured_spans("A$12; 18pm; $7.255", []), [])

    def test_metrics_require_both_span_and_label(self):
        correct = ("doc", 0, 5, "GPE")
        gold = {correct, ("doc", 10, 14, "ORG")}
        predicted = {correct, ("doc", 10, 14, "GPE")}
        result = scores(gold, predicted)
        self.assertEqual((result["precision"], result["recall"], result["f1"]), (0.5, 0.5, 0.5))
        self.assertEqual(scores(set(), set())["f1"], 0)


if __name__ == "__main__":
    unittest.main()
