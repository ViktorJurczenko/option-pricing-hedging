"""Tests for optionpricing.ml.hedging.hedge_config: a training run's settings and their rebuild from a checkpoint."""

import json
import math
import re

import pytest

from optionpricing.hedging.pnl import HedgeSettings
from optionpricing.hedging.risk import RiskMeasure
from optionpricing.hedging.settlement import physical_settlement
from optionpricing.ml.hedging.hedge_config import MAX_HALF_WIDTH, HedgeTrainConfig

# HedgeTrainConfig.to_dict and from_dict


def test_a_config_survives_a_json_file_with_its_nested_settings():
    # json, because a checkpoint and a history file hold plain values only: a function would fail here
    cfg = HedgeTrainConfig(
        hedging=HedgeSettings(rebalance_every=2, settlement=physical_settlement, fixed=0.05, kappa=0.01),
        risk=RiskMeasure("entropic", lam=0.5),
    )
    values = json.loads(json.dumps(cfg.to_dict()))
    assert values["hedging"]["settlement"] == "physical"
    assert HedgeTrainConfig.from_dict(values) == cfg


def test_to_dict_refuses_a_settlement_without_a_name():
    cfg = HedgeTrainConfig(hedging=HedgeSettings(settlement=lambda *args: args[0]))
    with pytest.raises(ValueError, match="add it to SETTLEMENT_NAMES"):
        cfg.to_dict()


def test_from_dict_refuses_an_unknown_settlement_name():
    values = HedgeTrainConfig().to_dict()
    values["hedging"]["settlement"] = "swap"
    with pytest.raises(ValueError, match="settlement must be one of"):
        HedgeTrainConfig.from_dict(values)


# Older configs: rounds 3 to 6 store learn_target, rounds 4 to 6 init_rho, round 3 init_logit and the w_lr of
# its learned threshold, and rounds 1 to 5 rho_max. Filled in with today's defaults, a config would no longer say
# what its run trained with, so it is refused.
@pytest.mark.parametrize(
    ("added", "removed"),
    [
        ({"learn_target": True}, ["gate_width"]),  # a field missing and a setting since removed
        ({"init_rho": 0.5}, []),
        ({"init_logit": -5.0, "w_lr": 0.1}, ["init_half_width"]),
        ({"rho_max": 0.9}, []),
    ],
)
def test_from_dict_refuses_a_config_of_an_older_version(added, removed):
    values = HedgeTrainConfig(lr=3e-3).to_dict() | added
    for name in removed:
        del values[name]
    missing = sorted(removed)
    with pytest.raises(ValueError, match=re.escape(f"missing {missing}, removed {sorted(added)}")):
        HedgeTrainConfig.from_dict(values)


@pytest.mark.parametrize(
    ("part", "change", "message"),
    [
        (
            "hedging",
            {"spread": 0.01},
            "the config's hedging was saved by an older version (missing [], removed ['spread'])",
        ),
        ("risk", {"beta": 1.0}, "the config's risk was saved by an older version (missing [], removed ['beta'])"),
    ],
)
def test_from_dict_refuses_nested_settings_of_an_older_version(part, change, message):
    # a removed key would otherwise be a bare TypeError from the nested dataclass
    values = HedgeTrainConfig(lr=3e-3).to_dict()
    values[part] |= change
    with pytest.raises(ValueError, match=re.escape(message)):
        HedgeTrainConfig.from_dict(values)


@pytest.mark.parametrize(("part", "name"), [("hedging", "kappa"), ("risk", "alpha")])
def test_from_dict_refuses_nested_settings_with_a_field_missing(part, name):
    # a missing key would otherwise take today's default without a word
    values = HedgeTrainConfig(lr=3e-3).to_dict()
    del values[part][name]
    with pytest.raises(
        ValueError, match=re.escape(f"the config's {part} was saved by an older version (missing ['{name}']")
    ):
        HedgeTrainConfig.from_dict(values)


def test_from_dict_refuses_a_config_without_the_gate():
    # the ungated runs of round 5 stored gate_width None: the hard decision is no longer an option
    values = HedgeTrainConfig(lr=3e-3).to_dict() | {"gate_width": None}
    with pytest.raises(ValueError, match="gate_width must be positive"):
        HedgeTrainConfig.from_dict(values)


# HedgeTrainConfig


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"activation": "sigmoid"}, "activation must be one of"),
        ({"batch_size": 0}, "batch_size must be >= 1"),
        ({"epochs": 0}, "epochs must be >= 1"),
        ({"depth": 0}, "depth must be >= 1"),
        ({"lr": 0.0}, "lr must be positive"),
        ({"lr": math.nan}, "lr must be positive"),
        ({"init_half_width": 0.0}, "init_half_width must be 'tuned' or in"),  # softplus never reaches 0
        ({"init_half_width": -0.1}, "init_half_width must be 'tuned' or in"),
        ({"init_half_width": math.inf}, "init_half_width must be 'tuned' or in"),
        ({"init_half_width": math.nan}, "init_half_width must be 'tuned' or in"),
        ({"init_half_width": "wide"}, "init_half_width must be 'tuned' or in"),
        # B-052: True is an int to Python, and was accepted as a 1-share band
        ({"init_half_width": True}, "init_half_width must be 'tuned' or in"),
        # past MAX_HALF_WIDTH, expm1 overflows when the width is mapped to the network's logit
        ({"init_half_width": MAX_HALF_WIDTH * 1.01}, "init_half_width must be 'tuned' or in"),
        ({"gate_width": 0.0}, "gate_width must be positive"),
        ({"gate_width": math.nan}, "gate_width must be positive"),
        ({"gate_width": None}, "gate_width must be positive"),  # the hard decision is no longer an option
    ],
)
def test_config_rejects_invalid_settings(overrides, match):
    with pytest.raises(ValueError, match=match):
        HedgeTrainConfig(**overrides)


def test_the_widest_allowed_half_width_maps_to_a_finite_logit():
    # MAX_HALF_WIDTH is the edge of the domain: it is accepted, and its logit is finite
    assert HedgeTrainConfig(init_half_width=MAX_HALF_WIDTH).init_half_width == MAX_HALF_WIDTH
    assert math.isfinite(math.log(math.expm1(MAX_HALF_WIDTH)))
