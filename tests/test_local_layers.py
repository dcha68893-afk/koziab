import pytest

from necpra_ai.knowledge import LocalKnowledgeIndex, build_grounded_prompt
from necpra_ai.memory import LocalMemoryStore
from necpra_ai.tools import LocalToolRegistry, ToolPermissionError


def test_local_knowledge_search_ranks_matching_source():
    index = LocalKnowledgeIndex([
        ("duka.txt", "Duka records stock, sales and product prices."),
        ("wallet.txt", "Wallet stores payment and transaction history."),
    ])
    results = index.search("How do I record stock in Duka?")
    assert results[0].source == "duka.txt"
    prompt = build_grounded_prompt("How do I record stock?", results)
    assert "Do not invent facts" in prompt
    assert "duka.txt" in prompt


def test_local_knowledge_rejects_empty_index():
    with pytest.raises(ValueError):
        LocalKnowledgeIndex([])


def test_memory_requires_confirmation_and_supports_edit_delete(tmp_path):
    store = LocalMemoryStore(tmp_path / "memory.sqlite")
    with pytest.raises(PermissionError):
        store.add("Prefers Kiswahili")
    memory_id = store.add("Prefers Kiswahili", user_confirmed=True)
    assert store.list()[0]["content"] == "Prefers Kiswahili"
    store.update(memory_id, "Prefers Kiswahili and English", user_confirmed=True)
    assert store.list()[0]["content"].endswith("English")
    store.delete(memory_id, user_confirmed=True)
    assert store.list() == []


def test_memory_requires_confirmation_for_delete(tmp_path):
    store = LocalMemoryStore(tmp_path / "memory.sqlite")
    memory_id = store.add("Note", user_confirmed=True)
    with pytest.raises(PermissionError):
        store.delete(memory_id)


def test_tool_registry_requires_permission_and_confirmation():
    registry = LocalToolRegistry()
    registry.register("read_stock", lambda args: {"count": args["sku"]}, "stock.read")
    registry.register("record_sale", lambda args: {"saved": args["amount"]},
                      "sales.write", requires_confirmation=True)
    assert registry.execute("read_stock", {"sku": "TOMATO"},
                            granted_permissions={"stock.read"})["count"] == "TOMATO"
    with pytest.raises(ToolPermissionError):
        registry.execute("record_sale", {"amount": 200},
                         granted_permissions={"sales.write"})
    with pytest.raises(ToolPermissionError):
        registry.execute("record_sale", {"amount": 200}, granted_permissions=set(),
                         confirmed=True)
    assert registry.execute("record_sale", {"amount": 200},
                             granted_permissions={"sales.write"}, confirmed=True)["saved"] == 200
