"""Model cache tests."""

from app import llm


def test_get_llm_caches_by_model_and_temperature(monkeypatch):
    created = []

    class FakeChat:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(llm, "ChatGroq", FakeChat)
    llm._llm_cache.clear()

    first = llm.get_llm(temperature=0)
    same = llm.get_llm(temperature=0)
    other_temperature = llm.get_llm(temperature=0.7)
    other_model = llm.get_llm(model_name="other-model", temperature=0)

    assert first is same
    assert first is not other_temperature
    assert first is not other_model
    assert len(created) == 3
    assert created[0]["temperature"] == 0
    assert created[1]["temperature"] == 0.7
    assert created[2]["model_name"] == "other-model"