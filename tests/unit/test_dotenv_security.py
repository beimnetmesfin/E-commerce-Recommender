from unittest.mock import MagicMock

import bamo.config as config


def test_development_loads_dotenv(monkeypatch):
    load_dotenv = MagicMock()
    dotenv_values = MagicMock(return_value={})

    monkeypatch.setattr(config, "load_dotenv", load_dotenv)
    monkeypatch.setattr(config, "dotenv_values", dotenv_values)
    monkeypatch.setenv("APP_ENV", "development")

    config._load_dotenv_for_nonproduction()

    load_dotenv.assert_called_once_with()
    dotenv_values.assert_not_called()


def test_test_environment_loads_dotenv(monkeypatch):
    load_dotenv = MagicMock()

    monkeypatch.setattr(config, "load_dotenv", load_dotenv)
    monkeypatch.setenv("APP_ENV", "test")

    config._load_dotenv_for_nonproduction()

    load_dotenv.assert_called_once_with()


def test_production_does_not_load_dotenv(monkeypatch):
    load_dotenv = MagicMock()
    dotenv_values = MagicMock()

    monkeypatch.setattr(config, "load_dotenv", load_dotenv)
    monkeypatch.setattr(config, "dotenv_values", dotenv_values)
    monkeypatch.setenv("APP_ENV", "production")

    config._load_dotenv_for_nonproduction()

    load_dotenv.assert_not_called()
    dotenv_values.assert_not_called()


def test_dotenv_production_environment_is_not_loaded(monkeypatch):
    load_dotenv = MagicMock()
    dotenv_values = MagicMock(
        return_value={"APP_ENV": "production"}
    )

    monkeypatch.setattr(config, "load_dotenv", load_dotenv)
    monkeypatch.setattr(config, "dotenv_values", dotenv_values)
    monkeypatch.delenv("APP_ENV", raising=False)

    config._load_dotenv_for_nonproduction()

    dotenv_values.assert_called_once_with()
    load_dotenv.assert_not_called()


def test_unknown_environment_does_not_load_dotenv(monkeypatch):
    load_dotenv = MagicMock()
    dotenv_values = MagicMock()

    monkeypatch.setattr(config, "load_dotenv", load_dotenv)
    monkeypatch.setattr(config, "dotenv_values", dotenv_values)
    monkeypatch.setenv("APP_ENV", "staging")

    config._load_dotenv_for_nonproduction()

    load_dotenv.assert_not_called()
    dotenv_values.assert_not_called()