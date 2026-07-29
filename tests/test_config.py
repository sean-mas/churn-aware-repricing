"""Tests that config.yaml is actually the source of the defaults."""

import pytest

from config import CONFIG_PATH, load_config


def test_ships_a_loadable_config():
    assert CONFIG_PATH.exists(), "config.yaml must ship with the repository"
    assert load_config() is not None


def test_committed_defaults_match_the_documented_experiment():
    cfg = load_config()
    assert cfg.months == 6
    assert cfg.runs == 50
    assert cfg.seed == 42
    assert cfg.num_customers == 3000


def test_book_size_is_derived_not_configured():
    cfg = load_config()
    assert cfg.num_customers == cfg.num_rms * cfg.customers_per_rm


def test_overrides_replace_only_the_named_fields():
    cfg = load_config()
    overridden = cfg.with_overrides(churn_alpha=-6.0, runs=5)
    assert overridden.churn_alpha == -6.0
    assert overridden.runs == 5
    assert overridden.months == cfg.months
    assert overridden.seed == cfg.seed


def test_none_overrides_are_ignored():
    """Unset CLI flags arrive as None and must not blank out the config."""
    cfg = load_config()
    assert cfg.with_overrides(churn_alpha=None, runs=None) == cfg


def test_config_is_immutable():
    cfg = load_config()
    with pytest.raises(Exception):
        cfg.churn_alpha = 0.0


def test_missing_key_fails_loudly(tmp_path):
    partial = tmp_path / "config.yaml"
    partial.write_text("population:\n  num_rms: 10\n")
    with pytest.raises(KeyError):
        load_config(partial)
