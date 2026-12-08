from __future__ import annotations

from gateway.cache import keys
from gateway.schemas import ChatCompletionRequest


def req(**kw) -> ChatCompletionRequest:
    base = {"model": "m", "messages": [{"role": "user", "content": "Hello there"}], "temperature": 0}
    base.update(kw)
    return ChatCompletionRequest.model_validate(base)


def test_same_request_same_key():
    assert keys.exact_key(req()) == keys.exact_key(req())


def test_whitespace_and_line_endings_are_normalized():
    a = req(messages=[{"role": "user", "content": "  Hello\r\nthere \n"}])
    b = req(messages=[{"role": "user", "content": "Hello\nthere"}])
    assert keys.exact_key(a) == keys.exact_key(b)


def test_inner_whitespace_is_significant():
    a = req(messages=[{"role": "user", "content": "def f():\n    return 1"}])
    b = req(messages=[{"role": "user", "content": "def f():\n return 1"}])
    assert keys.exact_key(a) != keys.exact_key(b)


def test_output_affecting_params_change_the_key():
    base = keys.exact_key(req())
    assert keys.exact_key(req(max_tokens=10)) != base
    assert keys.exact_key(req(top_p=0.5)) != base
    assert keys.exact_key(req(model="other")) != base
    assert keys.exact_key(req(stop="\n")) != base
    assert keys.exact_key(req(seed=1)) != base
    assert keys.exact_key(req(response_format={"type": "json_object"})) != base  # passthrough extra


def test_transport_fields_do_not_change_the_key():
    base = keys.exact_key(req())
    assert keys.exact_key(req(stream=True)) == base
    assert keys.exact_key(req(user="alice")) == base
    assert keys.exact_key(req(stream=True, stream_options={"include_usage": True})) == base


def test_default_values_are_filled_in():
    assert keys.exact_key(req()) == keys.exact_key(req(top_p=1.0, n=1))
    assert keys.exact_key(req(max_tokens=50)) == keys.exact_key(req(max_completion_tokens=50))
    assert keys.exact_key(req(stop="x")) == keys.exact_key(req(stop=["x"]))


def test_message_order_matters():
    a = req(messages=[{"role": "system", "content": "a"}, {"role": "user", "content": "b"}])
    b = req(messages=[{"role": "user", "content": "b"}, {"role": "system", "content": "a"}])
    assert keys.exact_key(a) != keys.exact_key(b)


def test_cacheability():
    assert keys.is_cacheable(req(), None)
    assert not keys.is_cacheable(req(temperature=None), None)  # OpenAI default is 1.0
    assert not keys.is_cacheable(req(temperature=0.7), None)
    assert not keys.is_cacheable(req(n=2), None)
    assert not keys.is_cacheable(req(tools=[{"type": "function", "function": {"name": "f"}}]), None)
    assert not keys.is_cacheable(req(), "no-cache")
    assert not keys.is_cacheable(req(), "max-age=0, No-Store")
    assert keys.is_cacheable(req(), "max-age=60")


def test_params_fingerprint_ignores_messages():
    a = req(messages=[{"role": "user", "content": "one"}])
    b = req(messages=[{"role": "user", "content": "two"}])
    assert keys.params_fingerprint(a) == keys.params_fingerprint(b)
    assert keys.params_fingerprint(a) != keys.params_fingerprint(req(max_tokens=5))


def test_semantic_text_includes_roles_and_text_parts():
    r = req(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": " What is Redis? "}]},
        ]
    )
    assert keys.semantic_text(r) == "system: Be brief.\nuser: What is Redis?"
