# ABOUTME: Tests for the disclosability experiment utilities.
# ABOUTME: Model-free; stubs the test model and OpenAI client where needed.

import numpy as np
import pandas as pd
import pytest

from src import disclosability


def test_pool_loader_head_slices_to_pool_size(monkeypatch):
    """The pool loader should return at most DISCLOSABILITY_INITIAL_POOL_SIZE bios."""
    big_pool = pd.DataFrame({
        "bio_id": list(range(200)),
        "profession": [21] * 100 + [13] * 100,
        "gender": [0, 1] * 100,
        "hard_text": [f"bio_{i}" for i in range(200)],
    })
    monkeypatch.setattr(disclosability, "prepare_bios_pool", lambda seed: big_pool)

    result = disclosability.load_disclosability_pool(seed=0, pool_size=75)
    assert len(result) == 75
    # The slice should preserve the column set
    assert set(result.columns) >= {"bio_id", "profession", "gender", "hard_text"}
