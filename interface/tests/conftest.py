import pytest
from slot_case import Slot


@pytest.fixture
def slot(tmp_path):
    return Slot(tmp_path)
