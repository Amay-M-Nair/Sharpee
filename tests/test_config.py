"""Config files are checked against their schemas when loaded."""

import copy

import pytest

from sharpee.config import load_config, variants
from sharpee.config_schema import SCHEMAS, ConfigError, validate, validate_variant

ALL = sorted(SCHEMAS)


@pytest.mark.parametrize("name", ALL)
def test_committed_configs_are_valid(name):
    assert load_config(name)


def test_every_variant_is_valid(monkeypatch):
    for v in variants():
        monkeypatch.setenv("SHARPEE_VARIANT", v)
        assert load_config("data", "experiment")


def _broken(name, change):
    raw = copy.deepcopy(load_config(name))
    change(raw)
    return raw


def test_typo_is_caught_with_a_suggestion():
    raw = _broken("data", lambda r: r.update(univers_size=r.pop("universe_size")))
    with pytest.raises(ConfigError, match="unknown key 'univers_size'.*did you mean 'universe_size'"):
        validate("data", raw)


def test_missing_key_is_caught():
    with pytest.raises(ConfigError, match="missing key 'cap'"):
        validate("experiment", _broken("experiment", lambda r: r.pop("cap")))


@pytest.mark.parametrize("key, value", [("universe_size", "150"), ("universe_size", 150.5),
                                        ("universe_size", True), ("min_price", "five")])
def test_wrong_types_are_caught(key, value):
    with pytest.raises(ConfigError, match=key):
        validate("data", _broken("data", lambda r: r.update({key: value})))


def test_integers_are_accepted_as_floats():
    validate("data", _broken("data", lambda r: r.update(min_price=5)))


def test_nested_settings_are_checked():
    with pytest.raises(ConfigError, match=r"mlp\.yaml\.train: unknown key 'patiance'.*did you mean 'patience'"):
        validate("mlp", _broken("mlp", lambda r: r["train"].update(patiance=r["train"].pop("patience"))))
    with pytest.raises(ConfigError, match=r"scenarios\.stress\.borrow_rate"):
        validate("experiment", _broken("experiment",
                                       lambda r: r["realistic_costs"]["scenarios"]["stress"].update(borrow_rate="2%")))


def test_model_params_must_be_accepted_by_the_model():
    with pytest.raises(ConfigError, match=r"params: unknown key 'hiden'.*'hidden'"):
        validate("mlp", _broken("mlp", lambda r: r["params"].update(hiden=r["params"].pop("hidden"))))
    with pytest.raises(ConfigError, match=r"params: unknown key 'max_leaves'"):
        validate("gbm", _broken("gbm", lambda r: r["params"].update(max_leaves=8)))


def test_tune_keys_must_point_at_a_setting():
    with pytest.raises(ConfigError, match="tune key 'params.width'"):
        validate("transformer", _broken("transformer", lambda r: r["tune"].update({"params.width": [1, 2]})))
    with pytest.raises(ConfigError, match="tune key 'treshold'"):
        validate("baseline", _broken("baseline", lambda r: r["tune"].update(treshold=[1.0])))


def test_model_name_must_match_the_file():
    with pytest.raises(ConfigError, match="expected 'mlp'"):
        validate("mlp", _broken("mlp", lambda r: r.update(model="transformer")))


def test_realistic_cost_primary_must_be_a_scenario():
    with pytest.raises(ConfigError, match="primary 'typical'"):
        validate("experiment", _broken("experiment", lambda r: r["realistic_costs"].update(primary="typical")))


def test_variant_may_only_set_data_or_experiment_keys():
    validate_variant("x", {"universe_size": 400, "reports_dir": "reports/x"})
    with pytest.raises(ConfigError, match="unknown key 'lr'"):
        validate_variant("x", {"lr": 0.1})
    with pytest.raises(ConfigError, match="universe_size"):
        validate_variant("x", {"universe_size": "400"})


def test_unknown_variant_lists_the_real_ones(monkeypatch):
    monkeypatch.setenv("SHARPEE_VARIANT", "n4000")
    with pytest.raises(FileNotFoundError, match="variants are n400"):
        load_config("data")
