"""The settings of a Deep Hedging training run, `HedgeTrainConfig`, and their defaults.

`train-hedge` builds one from its flags, `train_hedging_model` runs it and stores it in the checkpoint, and
`test-hedge` reads it back to test the network at the settings it was trained at.
"""

import math
from dataclasses import asdict, dataclass, field, fields

from optionpricing.hedging.pnl import HedgeSettings, Settlement
from optionpricing.hedging.risk import RiskMeasure
from optionpricing.hedging.settlement import cash_settlement, physical_settlement
from optionpricing.ml.hedging.hedge_model import GATE_WIDTH
from optionpricing.ml.surrogate.tree.tree_model import ACTIVATIONS

DEPTH = 4
WIDTH = 32  # 4 x 32, the network size of Imaki et al.'s band network
ACTIVATION = "silu"  # any key of ACTIVATIONS trains the band
EPOCHS = 50
# ~200 paths in a 95% tail (docs/results/hedging-training.md, "The risk: CVaR")
BATCH_SIZE = 4096
# the best of 1e-3, 3e-3 and 1e-2 on the full banks (docs/results/hedging-rounds.md, "Learning rates")
LR = 1e-2
SEED = 42  # the repo's usual seed
# Half-widths above this would overflow `expm1` when mapped to the network's logit, in shares. A band this wide
# never trades at all, so no real start comes near it.
MAX_HALF_WIDTH = 700.0
# The settlements a checkpoint, a report or a flag can name. A file cannot hold a function, so it stores the name.
SETTLEMENT_NAMES = {"cash": cash_settlement, "physical": physical_settlement}


def settlement_name(settlement: Settlement) -> str:
    """The name of a settlement function in `SETTLEMENT_NAMES`.

    Raises:
        ValueError: for a function without a name there. It can hedge, but not be saved.
    """
    for name, function in SETTLEMENT_NAMES.items():
        if function is settlement:
            return name
    raise ValueError(f"{settlement!r} has no name to be saved under: add it to SETTLEMENT_NAMES")


def hedging_to_dict(hedging: HedgeSettings) -> dict:
    """The settings as plain values, for a checkpoint or a JSON file, with the settlement as its name.

    Raises:
        ValueError: as `settlement_name`.
    """
    return {**asdict(hedging), "settlement": settlement_name(hedging.settlement)}


@dataclass(frozen=True)
class HedgeTrainConfig:
    """Everything a training run depends on: a run is reproduced from its config and its two banks.

    The start of the target `ρ` is not a setting: it follows the costs (`hedge_training.FEE_INIT_RHO`).

    Attributes:
        depth, width (int): hidden layers and units per layer of the `BandNetwork`, >= 1.
        activation (str): a key of `ACTIVATIONS`.
        init_half_width (float | str): the band's half-width on both sides at the start, in shares, in
            (0, `MAX_HALF_WIDTH`], or `"tuned"` for the best constant band on the training bank
            (`hedge_training.tuned_half_width`).
        gate_width (float): `η` of `band_trade`, in shares, > 0. It shapes gradients only, never a position.
        hedging (HedgeSettings): how the training hedges are booked.
        risk (RiskMeasure): the objective, which is also the validation score.
        epochs (int): passes over the training bank, >= 1.
        batch_size (int): scenarios per Adam step, >= 1. CVaR is a property of the batch's tail, so batches are large.
        lr (float): Adam's rate, constant, > 0.
        seed (int): seeds the weights' initialization and the batch order.

    Raises:
        ValueError: for a value outside its range above. `HedgeSettings` and `RiskMeasure` check their own fields.
    """

    depth: int = DEPTH
    width: int = WIDTH
    activation: str = ACTIVATION
    init_half_width: float | str = "tuned"
    gate_width: float = GATE_WIDTH
    hedging: HedgeSettings = field(default_factory=HedgeSettings)
    risk: RiskMeasure = field(default_factory=RiskMeasure)
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    lr: float = LR
    seed: int = SEED

    def __post_init__(self):
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(ACTIVATIONS)}, got {self.activation!r}")
        for name in ("depth", "width", "epochs", "batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if not (self.lr > 0 and math.isfinite(self.lr)):
            raise ValueError(f"lr must be positive and finite, got {self.lr}")
        width = self.init_half_width
        # a bool is an int to Python, so True would silently start at a 1-share band (.claude/BUGS.md, B-052)
        is_number = isinstance(width, (int, float)) and not isinstance(width, bool)
        if width != "tuned" and not (is_number and 0 < width <= MAX_HALF_WIDTH):
            raise ValueError(f"init_half_width must be 'tuned' or in (0, {MAX_HALF_WIDTH}] shares, got {width!r}")
        # None is `band_trade`'s hard decision, which the network never trains through
        if self.gate_width is None or not (self.gate_width > 0 and math.isfinite(self.gate_width)):
            raise ValueError(f"gate_width must be positive and finite, got {self.gate_width}")

    def to_dict(self) -> dict:
        """The config as plain values, for a checkpoint or a JSON file. `from_dict` rebuilds it.

        Raises:
            ValueError: as `settlement_name`, for a settlement that cannot be saved.
        """
        return {**asdict(self), "hedging": hedging_to_dict(self.hedging)}

    @classmethod
    def from_dict(cls, values: dict) -> "HedgeTrainConfig":
        """Rebuild a config from `to_dict`, as a checkpoint stores it.

        A config whose fields are not exactly the current ones was saved by another version. It is refused rather
        than filled in with today's defaults, which may not be what it trained with.

        Raises:
            ValueError: for a missing or an unknown field, in the config or in its `hedging` and `risk`, for an unknown
                settlement name, and as the constructors for an invalid value.
        """
        _check_fields(cls, values, "config")
        _check_fields(HedgeSettings, values["hedging"], "config's hedging")
        _check_fields(RiskMeasure, values["risk"], "config's risk")
        name = values["hedging"]["settlement"]
        if name not in SETTLEMENT_NAMES:
            raise ValueError(f"settlement must be one of {tuple(SETTLEMENT_NAMES)}, got {name!r}")
        hedging = HedgeSettings(**{**values["hedging"], "settlement": SETTLEMENT_NAMES[name]})
        return cls(**{**values, "hedging": hedging, "risk": RiskMeasure(**values["risk"])})


def _check_fields(kind: type, values: dict, label: str) -> None:
    """Raise ValueError unless the keys of `values` are exactly the fields of the dataclass `kind`, naming the
    missing and the removed ones, with `label` for what `values` is."""
    names = {f.name for f in fields(kind)}
    missing, removed = sorted(names - set(values)), sorted(set(values) - names)
    if missing or removed:
        raise ValueError(
            f"the {label} was saved by an older version (missing {missing}, removed {removed}): its training is "
            "reproduced only by the code of its time (git history)"
        )
