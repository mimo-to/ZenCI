from appcfg.loader import load_config


def test_file_and_env_override_truthy_values() -> None:
    cfg = load_config(
        file_cfg={"prefix": "/v2", "http": {"timeout_s": 10}},
        environ={"APP_HTTP_TIMEOUT_S": "5"},
    )
    assert cfg["prefix"] == "/v2"
    assert cfg["http"]["timeout_s"] == 5
    assert cfg["http"]["retries"] == 3


def test_env_falsy_overrides_defaults() -> None:
    cfg = load_config(environ={"APP_DEBUG": "false", "APP_HTTP_RETRIES": "0"})
    assert cfg["debug"] is False
    assert cfg["http"]["retries"] == 0
