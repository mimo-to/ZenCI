from collections.abc import Mapping
from typing import Any

from appcfg.defaults import default_config
from appcfg.env import parse_env_overrides
from appcfg.merge import merge_layers


def load_config(
    file_cfg: dict[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    *,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load effective configuration with precedence defaults < file_cfg < environ.

    Explicit falsy values (False, 0, "", []) in higher-precedence layers must override
    values from lower-precedence layers.
    """
    base = default_config() if defaults is None else defaults
    file_layer = {} if file_cfg is None else file_cfg
    env_layer = {} if environ is None else parse_env_overrides(environ)
    return merge_layers(base, file_layer, env_layer)
