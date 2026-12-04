from dataclasses import dataclass
import re

LABELS = (
    "PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "PRODUCT",
    "EVENT", "WORK_OF_ART", "LANGUAGE", "DATE", "TIME", "MONEY", "PERCENT",
)
LABEL_SET = frozenset(LABELS)
MODEL = "en_core_web_sm"

STRUCTURED_PATTERNS = (
    ("MONEY", re.compile(
        r"(?<![\w$])\$(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
        r"(?:\.[0-9]{1,2})?(?:[ \t]+(?:thousand|million|billion|trillion))?"
        r"(?!\w|[.,][0-9])", re.IGNORECASE)),
    ("TIME", re.compile(
        r"(?<![\w:])(?:0?[1-9]|1[0-2])(?::[0-5][0-9])?[ \t]*"
        r"(?:a\.m\.|p\.m\.|am|pm)(?![\w:])", re.IGNORECASE)),
)


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    start: int
    end: int


def complete_structured_spans(text: str, entities: list[Entity]) -> list[Entity]:
    """Recover explicit dollar amounts and clock times from the original text."""
    entities = list(entities)
    for label, pattern in STRUCTURED_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            overlaps = [entity for entity in entities if entity.start < end and start < entity.end]
            # Preserve conflicts with another label or broader model predictions.
            if any(entity.label != label or not (start <= entity.start and entity.end <= end)
                   for entity in overlaps):
                continue
            entities = [entity for entity in entities if entity not in overlaps]
            entities.append(Entity(match.group(), label, start, end))
    return sorted(entities, key=lambda entity: entity.start)


class SpacyPipeline:
    def __init__(self, *, span_rules: bool = True):
        import spacy
        from nltk.tokenize import PunktSentenceTokenizer
        from nltk.tokenize.punkt import PunktParameters

        try:
            self.nlp = spacy.load(
                MODEL, exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"]
            )
        except OSError as error:
            raise RuntimeError("Install the spaCy model using requirements.txt.") from error

        params = PunktParameters()
        params.abbrev_types.update({"dr", "mr", "mrs", "ms", "prof", "a.m", "p.m", "u.s"})
        self.sentences = PunktSentenceTokenizer(params)
        self.model_version = self.nlp.meta["version"]
        self.span_rules = span_rules

    def __call__(self, text: str) -> list[Entity]:
        sentences = ((text[start:end], start) for start, end in self.sentences.span_tokenize(text))
        entities = [
            Entity(ent.text, ent.label_, offset + ent.start_char, offset + ent.end_char)
            for doc, offset in self.nlp.pipe(sentences, as_tuples=True)
            for ent in doc.ents
            if ent.label_ in LABEL_SET
        ]
        return complete_structured_spans(text, entities) if self.span_rules else entities


def validate_entities(text: str, entities: list[Entity]) -> None:
    """Check the response contract against the unmodified input."""
    if not isinstance(entities, list):
        raise ValueError("The predictor must return a list of entities.")

    previous_end = 0
    for entity in entities:
        if (
            not isinstance(entity, Entity)
            or entity.label not in LABEL_SET
            or type(entity.start) is not int
            or type(entity.end) is not int
            or not previous_end <= entity.start < entity.end <= len(text)
            or text[entity.start:entity.end] != entity.text
        ):
            raise ValueError("Invalid entity label, order, or source span.")
        previous_end = entity.end
