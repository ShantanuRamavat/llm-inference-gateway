from __future__ import annotations

from pathlib import Path

from gateway.config import ModelKind, RoutingStrategy, expand_env, load_config, parse_config


def test_expand_env_with_defaults():
    env = {"A": "1", "EMPTY": ""}
    assert expand_env("${A} ${B:-two} ${EMPTY:-three} ${MISSING}", env) == "1 two three "


def test_disabled_and_keyless_backends_are_dropped_with_their_targets(monkeypatch):
    monkeypatch.delenv("SOME_KEY", raising=False)
    cfg = parse_config(
        """
backends:
  - {name: a, type: openai, base_url: "http://a/v1/"}
  - {name: b, type: openai, base_url: http://b, enabled: "${B_ON:-false}"}
  - {name: c, type: openai, base_url: http://c, api_key_env: SOME_KEY}
models:
  chat: {targets: [{backend: b, model: x}, {backend: a, model: y}, {backend: c, model: z}]}
  only-b: {targets: [{backend: b, model: x}]}
""",
        env={},
    )
    assert [b.name for b in cfg.backends] == ["a"]
    assert cfg.backends[0].base_url == "http://a/v1"
    assert [t.backend for t in cfg.models["chat"].targets] == ["a"]
    assert "only-b" not in cfg.models


def test_backend_with_api_key_is_kept(monkeypatch):
    monkeypatch.setenv("SOME_KEY", "secret")
    cfg = parse_config(
        "backends: [{name: c, type: openai, base_url: http://c, api_key_env: SOME_KEY}]\n"
        "models: {m: {targets: [{backend: c, model: z}]}}",
        env={},
    )
    assert cfg.backend("c").api_key == "secret"


def test_shipped_config_parses():
    cfg = load_config(Path(__file__).parents[2] / "config" / "gateway.yaml")
    assert cfg.models["mock-chat"].strategy is RoutingStrategy.LEAST_OUTSTANDING
    assert cfg.models["inclination"].kind is ModelKind.CLASSIFY
    assert cfg.backend("classifier").batching.max_batch_size == 32
