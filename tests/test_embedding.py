import numpy as np

from scamdetect.generate import generate, split
from scamdetect.models import EmbeddingLinear, HashingEncoder


def test_hashing_encoder_shape_and_norm():
    enc = HashingEncoder(dim=64)
    x = enc.encode(["hello", "नमस्ते", ""])
    assert x.shape == (3, 64)
    assert np.allclose(np.linalg.norm(x[:2], axis=1), 1.0)
    assert np.allclose(enc.encode(["hello"]), x[:1])


class CountingEncoder(HashingEncoder):
    def __init__(self):
        super().__init__(dim=32)
        self.calls = 0

    def encode(self, texts):
        self.calls += len(texts)
        return super().encode(texts)


def test_embedding_head_trains_and_caches():
    msgs = generate(variants_per_template=3)
    train, test = split(msgs, "train"), split(msgs, "test")
    enc = CountingEncoder()
    model = EmbeddingLinear(enc).fit([m.text for m in train], [m.y for m in train])
    p = model.predict_proba([m.text for m in test])
    assert len(p) == len(test) and all(0.0 <= v <= 1.0 for v in p)
    before = enc.calls
    model.predict_proba([m.text for m in test])
    assert enc.calls == before  # second pass is served from the cache
