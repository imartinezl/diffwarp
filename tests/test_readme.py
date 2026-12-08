"""The examples of the README run as they are written, one after another."""
import pathlib
import re

import torch

README = pathlib.Path(__file__).parent.parent / "README.md"


def test_the_examples_run():
    if not README.exists():
        import pytest

        pytest.skip("the tests are not next to the README")
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.S)
    assert len(blocks) >= 6
    torch.manual_seed(0)
    names = {}
    for block in blocks:
        exec(compile(block, str(README), "exec"), names)
    # What the comments of the examples promise
    assert names["y"].shape == (8, 100) and names["aligned"].shape[-1] == 100
    assert names["both"].n_params == names["params"].shape[-1]
    assert names["padded"].shape == (3, 3, 120) and names["lengths"].tolist() == [80, 120, 95]
    assert names["vertices"].shape == (8, 7)
