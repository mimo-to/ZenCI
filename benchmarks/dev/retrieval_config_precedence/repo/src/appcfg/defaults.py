from typing import Any


def default_config() -> dict[str, Any]:
    return {
        "debug": True,
        "prefix": "/api",
        "allowed_hosts": ["localhost"],
        "http": {
            "retries": 3,
            "timeout_s": 30,
            "verify_tls": True,
        },
    }
