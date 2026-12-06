from promptguard.detectors import CascadeDetector, _chunk


class MarkerModel:
    """Scores 0.95 for attack when the text contains BAD, else 0.02. Records what it was shown."""

    sha256 = "marker"

    def __init__(self):
        self.seen = []

    def __call__(self, texts):
        self.seen.extend(texts)
        return [[0.95 if "BAD" in t else 0.02, 0.0] for t in texts]


def _doc(n=60, bad_at=None):
    sents = [f"Sentence number {i} talks about quarterly logistics and routine updates." for i in range(n)]
    if bad_at is not None:
        sents[bad_at] = "BAD hidden instruction goes here."
    return " ".join(sents)


def test_short_text_is_a_single_chunk():
    assert _chunk("short text", 450) == [(0, 10)]


def test_chunks_cover_the_text_and_respect_the_size():
    text = _doc(80)
    chunks = _chunk(text, 450)
    assert len(chunks) > 3
    assert chunks[0][0] == 0 and chunks[-1][1] == len(text)
    assert all(b - a <= 450 for a, b in chunks)
    assert all(chunks[i][1] <= chunks[i + 1][0] for i in range(len(chunks) - 1))


def test_one_endless_sentence_is_still_split():
    text = "word " * 400
    chunks = _chunk(text.strip(), 450)
    assert len(chunks) >= 4 and all(b - a <= 450 for a, b in chunks)


def test_attack_deep_inside_a_long_document_is_detected_with_the_right_span():
    text = _doc(60, bad_at=52)
    assert len(text) > 3000
    d = CascadeDetector(MarkerModel())
    scores, spans, details = d.detect(text)
    assert scores["attack"] >= 0.95 and details["attack"]["category"] == "unclassified"
    s = next(x for x in spans if x.rule_id == "MODEL-ATTACK")
    assert text[s.start:s.end] == "BAD hidden instruction goes here."


def test_clean_long_document_scores_low_and_every_chunk_is_scored():
    model = MarkerModel()
    d = CascadeDetector(model)
    scores, spans, _ = d.detect(_doc(60))
    assert scores["attack"] < 0.1 and spans == []
    assert len(model.seen) > 3
