import pytest

import belastungsprobe as bp


@pytest.fixture(scope="session")
def data():
    return bp.synthetic_data(days=120, seed=1)


@pytest.fixture(scope="session")
def pipeline(data):
    return bp.train_pipeline(data, epochs=60)


@pytest.fixture(scope="session")
def tensors(data):
    return data.tensors()
