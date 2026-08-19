# Copyright (c) 2026 Bartosz Paradowski

"""Plot tests render into a non-interactive backend and close figures between tests."""

import matplotlib
import pytest

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
