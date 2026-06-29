"""Client request-parameter shaping (no network).

Sonnet 4.6 (the build pin) is called with temperature=0 for determinism. Opus
4.7+ and the Fable family removed the sampling parameters and 400 if
`temperature` is sent, so the client must omit it for them. A fake transport
captures the kwargs without a network call.
"""

from quorum.llm.client import LLMClient


class _FakeUsage:
    input_tokens = 10
    output_tokens = 5


class _FakeBlock:
    type = "tool_use"
    name = "emit_verdict"
    input = {"verdict": "agrees"}


class _FakeResponse:
    content = [_FakeBlock()]
    usage = _FakeUsage()


class _FakeMessages:
    def __init__(self):
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return _FakeResponse()


class _FakeClient:
    def __init__(self):
        self.messages = _FakeMessages()


def _client_with_fake(model):
    # Dummy key lets the SDK client construct; we then swap in a fake transport,
    # so no network call happens.
    client = LLMClient(model=model, api_key="dummy", spend_cap_usd=None)
    fake = _FakeClient()
    client._client = fake
    return client, fake


TOOL = {"name": "emit_verdict", "input_schema": {"type": "object", "properties": {}}}


def test_sonnet_sends_temperature():
    client, fake = _client_with_fake("claude-sonnet-4-6")
    client.complete_tool(system="s", user="u", tool=TOOL, cache_key="k", kind="detect")
    assert fake.messages.last_kwargs["temperature"] == 0.0


def test_opus_omits_temperature():
    client, fake = _client_with_fake("claude-opus-4-8")
    client.complete_tool(system="s", user="u", tool=TOOL, cache_key="k", kind="detect")
    assert "temperature" not in fake.messages.last_kwargs


def test_forced_tool_choice_and_pin():
    client, fake = _client_with_fake("claude-sonnet-4-6")
    client.complete_tool(system="s", user="u", tool=TOOL, cache_key="k", kind="detect")
    kw = fake.messages.last_kwargs
    assert kw["model"] == "claude-sonnet-4-6"
    assert kw["tool_choice"] == {"type": "tool", "name": "emit_verdict"}
