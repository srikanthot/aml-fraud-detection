import pytest

from fraudml.features import build_features
from fraudml.simulate import SimConfig, simulate

SMALL = SimConfig(
    n_customers=220, days=165, seed=11, ato_rate=0.15, structuring_rate=0.1, mule_rate=0.1, card_testing_rate=0.1
)


@pytest.fixture(scope="session")
def sim():
    return simulate(SMALL)


@pytest.fixture(scope="session")
def feats(sim):
    tx, customers = sim
    return build_features(tx, customers)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    from fraudml.train import run, save

    result = run(SMALL)
    root = tmp_path_factory.mktemp("run")
    save(result, root / "artifacts", root / "reports")
    return result, root
