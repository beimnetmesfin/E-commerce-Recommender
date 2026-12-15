
from dataclasses import replace

import pytest
from redis.exceptions import ConnectionError, RedisError

from bamo.caching.redis_client import RedisConnectionManager
from bamo.config import get_settings


class FakeRedis:
    def __init__(self, ping_result=True):
        self.ping_result = ping_result
        self.closed = False

    def ping(self):
        return self.ping_result

    def close(self):
        self.closed = True


@pytest.fixture
def redis_settings():
    return replace(
        get_settings(),
        redis_enabled=True,
        redis_url="redis://localhost:6379/0",
    )


def test_disabled_redis_does_not_create_client(redis_settings):
    settings = replace(redis_settings, redis_enabled=False)

    def factory(*args, **kwargs):
        pytest.fail("Redis client must not be created.")

    manager = RedisConnectionManager(settings, client_factory=factory)

    assert manager.connect() is False
    assert manager.available is False
    assert manager.client is None


def test_missing_redis_url_does_not_create_client(redis_settings):
    settings = replace(redis_settings, redis_url=None)

    def factory(*args, **kwargs):
        pytest.fail("Redis client must not be created.")

    manager = RedisConnectionManager(settings, client_factory=factory)

    assert manager.connect() is False
    assert manager.available is False
    assert manager.client is None


def test_successful_connection_initializes_client(redis_settings):
    fake_client = FakeRedis()

    def factory(url, **kwargs):
        assert url == redis_settings.redis_url
        assert kwargs["decode_responses"] is True
        assert kwargs["socket_connect_timeout"] == (
            redis_settings.redis_socket_connect_timeout
        )
        assert kwargs["socket_timeout"] == redis_settings.redis_socket_timeout
        assert kwargs["health_check_interval"] == (
            redis_settings.redis_health_check_interval
        )
        return fake_client

    manager = RedisConnectionManager(
        redis_settings,
        client_factory=factory,
    )

    assert manager.connect() is True
    assert manager.available is True
    assert manager.client is fake_client
    assert fake_client.closed is False


def test_successful_connection_is_not_recreated(redis_settings):
    fake_client = FakeRedis()
    factory_calls = 0

    def factory(url, **kwargs):
        nonlocal factory_calls
        factory_calls += 1
        return fake_client

    manager = RedisConnectionManager(
        redis_settings,
        client_factory=factory,
    )

    assert manager.connect() is True
    assert manager.connect() is True
    assert factory_calls == 1


def test_failed_ping_closes_client_and_bypasses_redis(redis_settings):
    fake_client = FakeRedis(ping_result=False)

    manager = RedisConnectionManager(
        redis_settings,
        client_factory=lambda *args, **kwargs: fake_client,
    )

    assert manager.connect() is False
    assert manager.available is False
    assert manager.client is None
    assert fake_client.closed is True


def test_connection_error_does_not_crash_application(redis_settings):
    def factory(*args, **kwargs):
        raise ConnectionError("Redis unavailable")

    manager = RedisConnectionManager(
        redis_settings,
        client_factory=factory,
    )

    assert manager.connect() is False
    assert manager.available is False
    assert manager.client is None


def test_redis_error_during_ping_is_handled(redis_settings):
    class FailingRedis(FakeRedis):
        def ping(self):
            raise RedisError("Redis command failed")

    fake_client = FailingRedis()

    manager = RedisConnectionManager(
        redis_settings,
        client_factory=lambda *args, **kwargs: fake_client,
    )

    assert manager.connect() is False
    assert manager.available is False
    assert manager.client is None
    assert fake_client.closed is True


def test_close_releases_client(redis_settings):
    fake_client = FakeRedis()

    manager = RedisConnectionManager(
        redis_settings,
        client_factory=lambda *args, **kwargs: fake_client,
    )

    assert manager.connect() is True

    manager.close()

    assert fake_client.closed is True
    assert manager.available is False
    assert manager.client is None


def test_close_without_connection_is_safe(redis_settings):
    manager = RedisConnectionManager(redis_settings)

    manager.close()

    assert manager.available is False
    assert manager.client is None


def test_close_failure_does_not_crash_application(redis_settings):
    class FailingCloseRedis(FakeRedis):
        def close(self):
            raise RedisError("Close failed")

    fake_client = FailingCloseRedis()

    manager = RedisConnectionManager(
        redis_settings,
        client_factory=lambda *args, **kwargs: fake_client,
    )

    assert manager.connect() is True

    manager.close()

    assert manager.available is False
    assert manager.client is None
