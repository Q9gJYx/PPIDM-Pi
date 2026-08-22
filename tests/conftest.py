"""Shared fixtures.

Seeds NumPy as well as torch. The manuscript's seeds are 42, 123, 456, 789 and
1011, described as algorithmic replicates within one fixed patient split rather
than independent clinical samples, so they are not reported as a spread.
"""

import numpy as np
import pytest
import torch

from ppidm_pi.scaffold import bin_scaffolds, canonical_waveform, scaffold_at


@pytest.fixture(autouse=True)
def _seed():
    """Seed both generators before every test."""
    torch.manual_seed(42)
    np.random.seed(42)


@pytest.fixture
def rng():
    """Explicit NumPy generator, for tests that would rather not rely on global state."""
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def canonical():
    """The canonical morphology, integrated once for the whole session."""
    return canonical_waveform()


@pytest.fixture(scope="session")
def k_scaffold():
    """t(c) for potassium at its reference concentration."""
    return scaffold_at("K+", 4.25)


@pytest.fixture(scope="session")
def k_bins():
    """The three potassium bin scaffolds, keyed by bin name."""
    return bin_scaffolds("K+")


@pytest.fixture
def dummy_ecg():
    """A 12-lead batch in the manuscript's phase-resampled representation."""
    return torch.randn(4, 12, 256)


@pytest.fixture
def dummy_labels():
    """Integer bin labels for ``dummy_ecg``."""
    return torch.randint(0, 3, (4,))
