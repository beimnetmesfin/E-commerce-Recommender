
import ipaddress
import math
import os
import re

from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit

from dotenv import load_dotenv, dotenv_values


def _load_dotenv_for_nonproduction() -> None:
    """Load local .env settings only for development and test."""

    configured_app_env = os.getenv("APP_ENV")

    if configured_app_env is None:
        dotenv_app_env = dotenv_values().get("APP_ENV")
        configured_app_env = dotenv_app_env or "development"

    app_env = configured_app_env.strip().lower()

    if app_env in {"development", "test"}:
        load_dotenv()


_load_dotenv_for_nonproduction()


ALLOWED_APP_ENVIRONMENTS = {
    "development",
    "test",
    "production",
}


_HOST_LABEL_PATTERN = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$"
)


def _read_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)

    if value is None:
        return default

    normalized = value.strip().lower()

    if normalized in {"true", "1", "yes", "on"}:
        return True

    if normalized in {"false", "0", "no", "off"}:
        return False

    raise ValueError(
        f"Environment variable {name} must be a valid boolean."
    )


def _read_positive_int(name: str, default: int) -> int:
    value = os.getenv(name)

    if value is None:
        return default

    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be an integer."
        ) from exc

    if parsed <= 0:
        raise ValueError(
            f"Environment variable {name} must be greater than zero."
        )

    return parsed


def _read_positive_float(name: str, default: float) -> float:
    value = os.getenv(name)

    if value is None:
        return default

    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be a positive finite number."
        ) from exc

    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(
            f"Environment variable {name} must be a positive finite number."
        )

    return parsed


def _is_valid_hostname(hostname: str) -> bool:
    if not hostname or len(hostname) > 253:
        return False

    try:
        ipaddress.IPv4Address(hostname)
        return True
    except ipaddress.AddressValueError:
        pass

    labels = hostname.split(".")

    return all(
        _HOST_LABEL_PATTERN.fullmatch(label) is not None
        for label in labels
    )


def _read_allowed_hosts(app_env: str) -> tuple[str, ...]:
    raw_value = os.getenv("BAMO_ALLOWED_HOSTS")

    if raw_value is None or not raw_value.strip():
        if app_env == "production":
            raise ValueError(
                "Production requires an explicit BAMO_ALLOWED_HOSTS "
                "allowlist."
            )

        return ("*",)

    entries = raw_value.split(",")

    if any(not entry.strip() for entry in entries):
        raise ValueError(
            "BAMO_ALLOWED_HOSTS must not contain empty entries."
        )

    allowed_hosts = []

    for raw_entry in entries:
        host = raw_entry.strip().lower().rstrip(".")

        if host == "*":
            if app_env == "production":
                raise ValueError(
                    "Production BAMO_ALLOWED_HOSTS must not contain "
                    "a wildcard."
                )

            allowed_hosts.append("*")
            continue

        if "*" in host:
            if not host.startswith("*.") or host.count("*") != 1:
                raise ValueError(
                    "BAMO_ALLOWED_HOSTS supports only leading "
                    "'*.' subdomain wildcards."
                )

            hostname = host[2:]
        else:
            hostname = host

        if not _is_valid_hostname(hostname):
            raise ValueError(
                "BAMO_ALLOWED_HOSTS contains an invalid hostname."
            )

        if host not in allowed_hosts:
            allowed_hosts.append(host)

    if not allowed_hosts:
        raise ValueError(
            "BAMO_ALLOWED_HOSTS must contain at least one hostname."
        )

    if "*" in allowed_hosts and len(allowed_hosts) > 1:
        raise ValueError(
            "A wildcard BAMO_ALLOWED_HOSTS entry cannot be combined "
            "with other entries."
        )

    return tuple(allowed_hosts)


def _validate_production_admin_token(token: str | None) -> None:
    if not token:
        raise ValueError(
            "Production requires a configured ADMIN_API_TOKEN."
        )

    if len(token) < 32:
        raise ValueError(
            "Production ADMIN_API_TOKEN must contain at least 32 characters."
        )

    normalized = token.lower()

    placeholder_prefixes = (
        "replace-with-",
        "your-",
        "change-me",
        "example",
    )

    if (
        normalized.startswith(placeholder_prefixes)
        or "placeholder" in normalized
    ):
        raise ValueError(
            "Production ADMIN_API_TOKEN must not contain a placeholder value."
        )


def _validate_production_redis_url(redis_url: str | None) -> None:
    """
    Require TLS and prevent URL parameters from disabling verification.

    Redis URLs may contain credentials, so validation errors must
    never include the supplied URL.
    """

    if not redis_url:
        raise ValueError(
            "Production requires a valid TLS-enabled REDIS_URL."
        )

    try:
        parsed = urlsplit(redis_url)

        if parsed.scheme.lower() != "rediss":
            raise ValueError

        hostname = parsed.hostname

        if not hostname:
            raise ValueError

        if any(character.isspace() for character in hostname):
            raise ValueError

        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            if not _is_valid_hostname(hostname.rstrip(".")):
                raise ValueError

        port = parsed.port

        if port is not None and not 1 <= port <= 65535:
            raise ValueError

        tls_options = {}

        for name, value in parse_qsl(
            parsed.query,
            keep_blank_values=True,
        ):
            if name not in {
                "ssl_cert_reqs",
                "ssl_check_hostname",
            }:
                continue

            tls_options.setdefault(name, []).append(value)

        for name, values in tls_options.items():
            if len(values) != 1:
                raise ValueError

            value = values[0].strip().lower()

            if name == "ssl_cert_reqs" and value != "required":
                raise ValueError

            if name == "ssl_check_hostname" and value != "true":
                raise ValueError

    except ValueError as exc:
        raise ValueError(
            "Production REDIS_URL must use rediss://, contain a valid "
            "hostname and port, and preserve TLS certificate and "
            "hostname verification."
        ) from exc


@dataclass(frozen=True)
class Settings:
    app_env: str
    log_level: str
    admin_api_token: str | None
    allowed_hosts: tuple[str, ...]

    redis_enabled: bool
    redis_url: str | None
    redis_recommendation_ttl: int
    redis_socket_connect_timeout: float
    redis_socket_timeout: float
    redis_health_check_interval: int

    rate_limit_enabled: bool
    rate_limit_tenant_requests: int
    rate_limit_ip_requests: int
    rate_limit_admin_requests: int
    rate_limit_window_seconds: int

    index_generation_cleanup_interval_seconds: int
    index_tenant_lock_timeout_seconds: int


def get_settings() -> Settings:
    """Read and validate application settings."""

    app_env = os.getenv(
        "APP_ENV",
        "development",
    ).strip().lower()

    if app_env not in ALLOWED_APP_ENVIRONMENTS:
        allowed = ", ".join(sorted(ALLOWED_APP_ENVIRONMENTS))
        raise ValueError(
            f"APP_ENV must be one of: {allowed}."
        )

    admin_api_token = os.getenv("ADMIN_API_TOKEN")
    if admin_api_token is not None:
        admin_api_token = admin_api_token.strip() or None

    redis_url = os.getenv("REDIS_URL")
    if redis_url is not None:
        redis_url = redis_url.strip() or None

    allowed_hosts = _read_allowed_hosts(app_env)

    redis_enabled = _read_bool("REDIS_ENABLED", False)

    rate_limit_enabled = _read_bool(
        "RATE_LIMIT_ENABLED",
        app_env == "production",
    )

    if app_env == "production":
        if not rate_limit_enabled:
            raise ValueError(
                "Rate limiting must be enabled in production."
            )

        if not redis_enabled:
            raise ValueError(
                "Production requires REDIS_ENABLED=true and REDIS_URL "
                "for distributed rate limiting."
            )

        _validate_production_redis_url(redis_url)
        _validate_production_admin_token(admin_api_token)

    return Settings(
        app_env=app_env,
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        admin_api_token=admin_api_token,
        allowed_hosts=allowed_hosts,

        redis_enabled=redis_enabled,
        redis_url=redis_url,
        redis_recommendation_ttl=_read_positive_int(
            "REDIS_RECOMMENDATION_TTL",
            300,
        ),
        redis_socket_connect_timeout=_read_positive_float(
            "REDIS_SOCKET_CONNECT_TIMEOUT",
            2.0,
        ),
        redis_socket_timeout=_read_positive_float(
            "REDIS_SOCKET_TIMEOUT",
            2.0,
        ),
        redis_health_check_interval=_read_positive_int(
            "REDIS_HEALTH_CHECK_INTERVAL",
            30,
        ),

        rate_limit_enabled=rate_limit_enabled,
        rate_limit_tenant_requests=_read_positive_int(
            "RATE_LIMIT_TENANT_REQUESTS",
            300,
        ),
        rate_limit_ip_requests=_read_positive_int(
            "RATE_LIMIT_IP_REQUESTS",
            120,
        ),
        rate_limit_admin_requests=_read_positive_int(
            "RATE_LIMIT_ADMIN_REQUESTS",
            30,
        ),
        rate_limit_window_seconds=_read_positive_int(
            "RATE_LIMIT_WINDOW_SECONDS",
            60,
        ),

        index_generation_cleanup_interval_seconds=_read_positive_int(
            "BAMO_INDEX_CLEANUP_INTERVAL_SECONDS",
            86400,
        ),
        index_tenant_lock_timeout_seconds=_read_positive_int(
            "BAMO_INDEX_TENANT_LOCK_TIMEOUT_SECONDS",
            5,
        ),
    )
