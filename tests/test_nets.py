"""The score network and classifier.

These are implementation choices, not method claims: the manuscript specifies no
architecture. The tests below check the contract the rest of the package relies
on (shapes, conditioning, gradient flow), and deliberately assert nothing about
depth, width or capacity, because nothing in the paper fixes those.
"""

import pytest
import torch

from ppidm_pi.nets import BinClassifier1d, ScoreNet1d


@pytest.fixture
def net():
    return ScoreNet1d(base_channels=8, channel_mults=(1, 2))


class TestScoreNet:
    def test_output_matches_input_shape(self, net, dummy_ecg, dummy_labels):
        t = torch.rand(4)
        assert net(dummy_ecg, t, dummy_labels).shape == dummy_ecg.shape

    def test_zero_initialized_output(self, net, dummy_ecg, dummy_labels):
        """The final convolution starts at zero, so the initial score is exactly zero."""
        out = net(dummy_ecg, torch.rand(4), dummy_labels)
        assert torch.allclose(out, torch.zeros_like(out))

    def test_label_changes_the_output(self, net, dummy_ecg):
        for p in net.parameters():
            torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else None
        t = torch.rand(4)
        a = net(dummy_ecg, t, torch.zeros(4, dtype=torch.long))
        b = net(dummy_ecg, t, torch.full((4,), 2, dtype=torch.long))
        assert not torch.allclose(a, b)

    def test_time_changes_the_output(self, net, dummy_ecg, dummy_labels):
        for p in net.parameters():
            torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else None
        a = net(dummy_ecg, torch.full((4,), 0.05), dummy_labels)
        b = net(dummy_ecg, torch.full((4,), 0.95), dummy_labels)
        assert not torch.allclose(a, b)

    def test_sigma_divides_the_raw_field(self, net, dummy_ecg, dummy_labels):
        """Passing sigma returns the score; omitting it returns the raw field."""
        for p in net.parameters():
            torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else None
        t = torch.rand(4)
        sigma = torch.full((4, 1, 1), 0.5)
        raw = net(dummy_ecg, t, dummy_labels)
        scaled = net(dummy_ecg, t, dummy_labels, sigma=sigma)
        assert torch.allclose(scaled, raw / sigma, atol=1e-6)

    def test_gradients_reach_every_parameter(self, net, dummy_ecg, dummy_labels):
        net(dummy_ecg, torch.rand(4), dummy_labels).sum().backward()
        assert all(p.grad is not None for p in net.parameters())

    @pytest.mark.parametrize("length", [128, 250, 256])
    def test_handles_lengths_that_are_not_powers_of_two(self, net, length):
        x = torch.randn(2, 12, length)
        out = net(x, torch.rand(2), torch.zeros(2, dtype=torch.long))
        assert out.shape == x.shape

    def test_output_is_finite(self, net, dummy_ecg, dummy_labels):
        for p in net.parameters():
            torch.nn.init.normal_(p, std=0.1) if p.dim() > 1 else None
        assert torch.all(torch.isfinite(net(dummy_ecg, torch.rand(4), dummy_labels)))


class TestClassifier:
    def test_logit_shape(self, dummy_ecg):
        assert BinClassifier1d()(dummy_ecg).shape == (4, 3)

    def test_gradients_reach_every_parameter(self, dummy_ecg, dummy_labels):
        clf = BinClassifier1d()
        torch.nn.functional.cross_entropy(clf(dummy_ecg), dummy_labels).backward()
        assert all(p.grad is not None for p in clf.parameters())

    def test_length_agnostic(self):
        """Global pooling means the head does not depend on the beat length."""
        clf = BinClassifier1d()
        assert clf(torch.randn(2, 12, 128)).shape == clf(torch.randn(2, 12, 512)).shape

    def test_output_is_finite(self, dummy_ecg):
        assert torch.all(torch.isfinite(BinClassifier1d()(dummy_ecg)))
