from copy import deepcopy

from appcfg.loader import load_config


def test_empty_string_and_empty_list_override_defaults() -> None:
    cfg = load_config(
        file_cfg={"prefix": "", "allowed_hosts": []},
        environ={"APP_HTTP_VERIFY_TLS": "off"},
    )
    assert cfg["prefix"] == ""
    assert cfg["allowed_hosts"] == []
    assert cfg["http"]["verify_tls"] is False


def test_env_empty_hosts_and_prefix_override_file() -> None:
    cfg = load_config(
        file_cfg={"prefix": "/v1", "allowed_hosts": ["example.com"], "debug": True},
        environ={"APP_PREFIX": "", "APP_ALLOWED_HOSTS": "", "APP_DEBUG": "0"},
    )
    assert cfg["prefix"] == ""
    assert cfg["allowed_hosts"] == []
    assert cfg["debug"] is False


def test_empty_dict_in_override_does_not_clobber_nested_dict_or_mutate_inputs() -> None:
    defaults = {"http": {"retries": 3, "verify_tls": True}, "tags": ["a"]}
    empty_override = {"http": {}}
    merged = load_config(file_cfg=empty_override, defaults=defaults)
    assert merged["http"] == {"retries": 3, "verify_tls": True}

    file_cfg = {"http": {"retries": 0}, "tags": []}
    snap_defaults = deepcopy(defaults)
    snap_file = deepcopy(file_cfg)
    cfg = load_config(file_cfg=file_cfg, defaults=defaults)
    cfg["http"]["retries"] = 99
    cfg["tags"].append("mutated")
    assert defaults == snap_defaults
    assert file_cfg == snap_file


def test_scalar_replaces_dict_and_none_is_preserved() -> None:
    cfg = load_config(
        defaults={"feature": {"enabled": True}, "flag": {"enabled": True}},
        file_cfg={"feature": None, "flag": False, "extra": {}},
    )
    assert cfg["feature"] is None
    assert cfg["flag"] is False
    assert cfg["extra"] == {}
