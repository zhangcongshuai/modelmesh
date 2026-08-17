from modelmesh import ChatRequest, Message, Role


def test_request_extra_fields_preserved():
    req = ChatRequest(
        model="openai/gpt-4o",
        messages=[Message(role=Role.USER, content="hi")],
        frequency_penalty=0.5,  # vendor-specific, passed through
    )
    d = req.to_dict()
    assert d["frequency_penalty"] == 0.5
    assert d["messages"][0]["role"] == "user"


def test_tool_call_roundtrip():
    msg = Message(
        role=Role.ASSISTANT,
        content=None,
        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    )
    assert msg.tool_calls[0].function.name == "f"
