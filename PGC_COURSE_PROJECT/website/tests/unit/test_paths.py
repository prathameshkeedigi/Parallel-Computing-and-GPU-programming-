"""Q4: the website uses gpusim unchanged, through core/paths.py only."""
import sys
from core import paths


def test_Q4_gpusim_imported_from_simulator_folder():
    assert paths.simulate.__module__ == "gpusim"
    assert sys.modules["gpusim"].__file__.startswith(str(paths.ROOT / "simulator"))
    assert "validate_dual" not in sys.modules


def test_Q4_policy_registry_matches_simulator_names():
    from core import policies
    assert list(policies.POLICIES) == ["fifo", "sjf", "backfill", "qssf", "pbf", "befifo", "qssf_be"]
    for p in policies.POLICIES.values():
        assert p.rule and p.name and p.runtime_info in {"none", "predicted"}
