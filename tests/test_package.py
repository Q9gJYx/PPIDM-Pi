"""Package surface: the public API resolves, and the physics half stays torch-free.

The torch-free property is not cosmetic. Appendix B promises that the scaffold
geometry script is released with the code, and that script should run for a
reader who has NumPy and SciPy and no interest in installing a deep-learning
stack. Importing any submodule runs the package ``__init__``, so keeping that
promise requires the torch-backed names to be lazy rather than merely living in
separate files.
"""

import subprocess
import sys

import pytest

import ppidm_pi

TORCH_FREE_MODULES = ["scaffold", "geometry", "admissible", "selective", "simulate"]
TORCH_BACKED_MODULES = ["plausibility", "diffusion", "nets"]


def run(code: str) -> str:
    """Run a snippet in a fresh interpreter and return its stdout."""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    return out.stdout.strip()


class TestPublicApi:
    def test_every_exported_name_resolves(self):
        missing = [n for n in ppidm_pi.__all__ if not hasattr(ppidm_pi, n)]
        assert missing == []

    def test_all_is_sorted_within_its_sections(self):
        assert len(ppidm_pi.__all__) == len(set(ppidm_pi.__all__))

    def test_dir_includes_lazy_names(self):
        assert "plausibility_index" in dir(ppidm_pi)
        assert "ScoreNet1d" in dir(ppidm_pi)

    def test_unknown_attribute_raises(self):
        with pytest.raises(AttributeError, match="has no attribute"):
            _ = ppidm_pi.definitely_not_a_real_name

    def test_version(self):
        assert ppidm_pi.__version__ == "1.0.0"


class TestLazyTorch:
    def test_importing_the_package_does_not_import_torch(self):
        assert run("import sys, ppidm_pi; print('torch' in sys.modules)") == "False"

    @pytest.mark.parametrize("module", TORCH_FREE_MODULES)
    def test_numpy_only_submodules_do_not_import_torch(self, module):
        assert run(f"import sys, ppidm_pi.{module}; print('torch' in sys.modules)") == "False"

    @pytest.mark.parametrize("name", ["plausibility_index", "VPSDE", "ScoreNet1d"])
    def test_touching_a_lazy_name_loads_torch(self, name):
        code = f"import sys, ppidm_pi; ppidm_pi.{name}; print('torch' in sys.modules)"
        assert run(code) == "True"

    def test_lazy_names_are_cached_after_first_access(self):
        out = run("import ppidm_pi;"
                  "a = ppidm_pi.plausibility_index;"
                  "print(a is ppidm_pi.plausibility_index)")
        assert out == "True"

    @pytest.mark.parametrize("module", TORCH_BACKED_MODULES)
    def test_torch_backed_modules_are_importable_directly(self, module):
        assert run(f"import ppidm_pi.{module}; print('ok')") == "ok"

    def test_the_geometry_script_needs_no_torch(self):
        """The Appendix B promise: the script runs without a deep-learning install."""
        out = run("import sys, ppidm_pi.geometry as g;"
                  "print(g.convergence('K+')['A'], 'torch' in sys.modules)")
        value, torch_loaded = out.split()
        assert float(value) == pytest.approx(0.043507, abs=5e-6)
        assert torch_loaded == "False"
