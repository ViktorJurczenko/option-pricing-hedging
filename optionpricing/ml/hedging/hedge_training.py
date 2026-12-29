"""Train the band network by Deep Hedging: minimize a risk measure of the terminal P&L by backpropagation.

Each step hedges a full batch of the training bank through `hedge_pnl` and lowers a risk measure of its P&Ls by Adam.
The gradient flows through every hedge date of every path, so the objective is the metric the hedger is judged on.
After every epoch the network is scored on the validation bank by the same risk measure, computed exactly, and the
best epoch is kept.

Three choices keep training stable under a fixed fee, each explained in `docs/results/hedging-training.md`, "The
training step":
- the CVaR threshold is each batch's own quantile, so the tail is never empty (`_objective`);
- the network starts at the best constant band, not at the delta hedge (`_initial_network`);
- a guard skips or clips a gradient spike before Adam sees it (`spike_cap`).
"""

import math
import os
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
from tqdm import tqdm

from optionpricing.hedging.baselines import band_hedge
from optionpricing.hedging.pnl import HedgeOutcome, HedgeSettings
from optionpricing.hedging.risk import RiskMeasure, cvar_loss
from optionpricing.ml.hedging.hedge_baselines import BAND_WIDTHS, tune_baseline
from optionpricing.ml.hedging.hedge_config import HedgeTrainConfig
from optionpricing.ml.hedging.hedge_dataset import HedgeDataset, hedge_bank, hedge_batch
from optionpricing.ml.hedging.hedge_model import BandNetwork, fit_feature_stats, network_hedger

# The target's start under a fixed fee, halfway from the edge to delta. Under a fee, starts from 0.1 to 0.85 all end
# with a median ρ between 0.33 and 0.73 and the same tail (docs/results/hedging-rounds.md, "Round 5"). Without a
# fee the start is the network's default, ρ = 0.006: at 1% and 0.1% alone the learned ρ is 0.007 to 0.013 at
# η = 0.3 ("Round 4").
FEE_INIT_RHO = 0.5
# The narrowest starting half-width, in shares: softplus(-5), the delta hedge to within 0.0067 shares. A tuned
# width of 0 (no cost) starts here, since softplus never reaches 0.
MIN_HALF_WIDTH = math.log1p(math.exp(-5.0))

# The spike guard. The thresholds are generous on purpose: they only need to catch a spike, which is 1,000 to
# 1e16 times the usual norm (docs/results/hedging-rounds.md, "What froze, and why").
GUARD_WINDOW = 50  # kept steps the median is taken over, about 4 epochs of the full banks
GUARD_WARMUP = 20  # kept steps before clipping starts, so the median is not that of a handful of steps
# The clip, in medians. An epoch's largest step reached 4.6 times the epoch's mean norm in the confirmation runs
# (docs/results/hedging-rounds.md, "The confirmation runs"), so a clip at 5 caught ordinary steps. 10 leaves them
# room, sits 100 times below the smallest spike, and a step at the cap barely moves Adam's second moment (about 10%).
GUARD_FACTOR = 10.0


class TrainReport(NamedTuple):
    """What `train_hedging_model` returns.

    Attributes:
        model (BandNetwork): the best network on validation, on the CPU.
        history (list[dict]): one dict per epoch, epoch 0 being the untrained network. Each holds `epoch`,
            `valid_score` (the validation risk, lower is better), `valid_mean_pnl` and `valid_mean_costs` in dollars,
            and the epoch's steps as `EpochStats.summary` gives them.
        best_epoch (int): the epoch whose network is returned, 0 if training never beat the untrained network.
        init_half_width (float): the half-width the network started at, in shares, tuned or from the config.
    """

    model: BandNetwork
    history: list[dict]
    best_epoch: int
    init_half_width: float


@dataclass
class EpochStats:
    """Running totals of one epoch's training steps. A new one, with no step, describes epoch 0.

    Attributes:
        total_loss (float): sum of the kept steps' training objective.
        norms (list[float]): the network's gradient norm at each kept step, before clipping.
        w (float): the CVaR threshold of the last step, NaN for the other objectives.
        zero_grad_steps (int): steps whose gradient was exactly 0, the sign of a frozen network.
        skipped_steps (int): steps skipped for a non-finite gradient.
        clipped_steps (int): steps clipped by the spike guard.
        tail_paths (int): paths in the CVaR tail, over the epoch's steps.
        tail_unhedged_paths (int): those of them that never held a share.
    """

    total_loss: float = 0.0
    norms: list[float] = field(default_factory=list)
    w: float = math.nan
    zero_grad_steps: int = 0
    skipped_steps: int = 0
    clipped_steps: int = 0
    tail_paths: int = 0
    tail_unhedged_paths: int = 0

    def summary(self) -> dict[str, float]:
        """The history's entries for the epoch: `train_loss` (the mean objective), `w`, `grad_norm_mean`,
        `grad_norm_max`, the three step counts, and `tail_never_hedged` (the share of the tail's paths that never held
        a share). A mean or a share over nothing is NaN."""
        kept = len(self.norms)
        return {
            "train_loss": self.total_loss / kept if kept else math.nan,
            "w": self.w,
            "grad_norm_mean": sum(self.norms) / kept if kept else math.nan,
            "grad_norm_max": max(self.norms) if kept else math.nan,
            "zero_grad_steps": self.zero_grad_steps,
            "skipped_steps": self.skipped_steps,
            "clipped_steps": self.clipped_steps,
            "tail_never_hedged": self.tail_unhedged_paths / self.tail_paths if self.tail_paths else math.nan,
        }


def tuned_half_width(dataset: HedgeDataset, hedging: HedgeSettings, risk: RiskMeasure, batch_size: int) -> float:
    """The half-width of the best constant band on a bank, over `BAND_WIDTHS`, and at least `MIN_HALF_WIDTH`.

    The band tuned is `band_hedge` trading to its edge. The network's own trades go further under a fee, so for it
    this is a good starting width, not the best one.

    Args:
        dataset (HedgeDataset): the bank tuned on, the training bank, so the validation bank stays out of training.
        hedging (HedgeSettings): how the hedges are booked.
        risk (RiskMeasure): the measure the band is tuned by.
        batch_size (int): scenarios hedged at a time. It only affects speed and memory.

    Returns:
        float: the half-width, in shares.
    """
    best, _ = tune_baseline(band_hedge, BAND_WIDTHS, dataset, hedging, risk, batch_size)
    return max(best, MIN_HALF_WIDTH)


def _initial_network(dataset: HedgeDataset, config: HedgeTrainConfig) -> tuple[BandNetwork, float]:
    """The untrained network and its starting half-width, in shares: a constant band, with inputs standardized by
    `dataset`'s statistics.

    Started at the delta hedge instead, a network under a fee first has to widen its band about 30 times, the phase
    where it froze or overshot (docs/results/hedging-rounds.md, "What froze, and why").
    """
    mean, std = fit_feature_stats(dataset, config.batch_size)
    half_width = config.init_half_width
    if half_width == "tuned":
        half_width = tuned_half_width(dataset, config.hedging, config.risk, config.batch_size)
    torch.manual_seed(config.seed)  # the weights' initialization
    model = BandNetwork(
        mean,
        std,
        depth=config.depth,
        width=config.width,
        init_logit=math.log(math.expm1(half_width)),  # softplus of the logit is the half-width
        activation=config.activation,
        init_rho=FEE_INIT_RHO if config.hedging.fixed > 0 else None,  # None is the network's default, 0.006
        gate_width=config.gate_width,
    )
    return model, half_width


def _objective(outcome: HedgeOutcome, risk: RiskMeasure, stats: EpochStats) -> torch.Tensor:
    """The training loss of a batch, recording the CVaR threshold and tail in `stats`.

    For CVaR it is the Rockafellar-Uryasev form at `w` = the batch loss's `alpha`-quantile, taken afresh at every
    step. There its gradient is the batch's CVaR gradient, and the tail always holds paths. A learned `w` lagged
    behind a fast-falling loss, emptied the tail and froze the network (.claude/BUGS.md, B-043).
    """
    pnl = outcome.pnl
    if risk.name != "cvar":
        return risk.loss(pnl)
    loss = -pnl.detach()
    threshold = torch.quantile(loss.to(torch.float64), risk.alpha).to(pnl.dtype)
    tail = loss > threshold
    stats.w = float(threshold)
    stats.tail_paths += int(tail.sum())
    stats.tail_unhedged_paths += int((tail & (outcome.positions.detach() == 0).all(dim=1)).sum())
    return cvar_loss(pnl, threshold, risk.alpha)


def spike_cap(recent_norms) -> float | None:
    """The norm a step's gradient is clipped to: `GUARD_FACTOR` times the median of the last kept steps' norms.

    One spike fills Adam's second moment and throws the network into heavy trading (.claude/BUGS.md, B-045).

    Args:
        recent_norms: the gradient norms of the last kept steps with a nonzero gradient, at most `GUARD_WINDOW` of
            them, all finite and positive. A zero norm is left out: with half the window at 0, the cap would be 0
            and every later step clipped to nothing (.claude/BUGS.md, B-051).

    Returns:
        float | None: the cap, or None while there are fewer than `GUARD_WARMUP` norms (no clip yet).
    """
    if len(recent_norms) < GUARD_WARMUP:
        return None
    return GUARD_FACTOR * statistics.median(recent_norms)


def _guarded_step(
    loss: torch.Tensor,
    params: list[torch.Tensor],
    optimizer: torch.optim.Optimizer,
    recent_norms: deque,
    stats: EpochStats,
) -> None:
    """Backpropagate `loss` and take one Adam step, unless the gradient is not finite, clipped at `spike_cap`.

    `recent_norms` is the guard's window, updated in place, and `stats` the epoch's `EpochStats`.
    """
    optimizer.zero_grad()
    loss.backward()
    norm = float(torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None]))
    if not math.isfinite(norm):
        stats.skipped_steps += 1
        return
    cap = spike_cap(recent_norms)
    if cap is not None and norm > cap:
        torch.nn.utils.clip_grads_with_norm_(params, cap, torch.tensor(norm))
        stats.clipped_steps += 1
    if norm > 0:
        recent_norms.append(norm)
    else:
        stats.zero_grad_steps += 1
    optimizer.step()
    stats.total_loss += float(loss.detach())
    stats.norms.append(norm)


def _train_epoch(
    model: BandNetwork,
    dataset: HedgeDataset,
    config: HedgeTrainConfig,
    optimizer: torch.optim.Optimizer,
    order: torch.Tensor,
    recent_norms: deque,
) -> EpochStats:
    """One pass over `dataset` in `order`, one guarded Adam step per full batch.

    The scenarios left over after the last full batch sit the epoch out, since a small last step is a noisy one
    (.claude/BUGS.md, B-049). A bank smaller than a batch is one step.
    """
    model.train()
    hedger, params, stats = network_hedger(model), list(model.parameters()), EpochStats()
    for step in range(max(len(dataset) // config.batch_size, 1)):
        batch = order[step * config.batch_size : (step + 1) * config.batch_size]
        outcome = hedge_batch(hedger, dataset, batch, config.hedging)
        if outcome.pnl.requires_grad:  # else no scenario of the batch had a hedge date: the network played no part
            _guarded_step(_objective(outcome, config.risk, stats), params, optimizer, recent_norms, stats)
    return stats


def _validate(model: BandNetwork, dataset: HedgeDataset, config: HedgeTrainConfig) -> dict[str, float]:
    """The history's validation entries for `model`: the exact risk, the mean P&L and the mean costs on `dataset`."""
    model.eval()
    outcome = hedge_bank(network_hedger(model), dataset, config.hedging, config.batch_size)
    return {
        "valid_score": float(config.risk.loss(outcome.pnl)),
        "valid_mean_pnl": float(outcome.pnl.mean()),
        "valid_mean_costs": float(outcome.costs.mean()),
    }


def train_hedging_model(
    train_path: str | os.PathLike,
    valid_path: str | os.PathLike,
    config: HedgeTrainConfig = HedgeTrainConfig(),  # noqa: B008 (frozen dataclass, immutable)
    checkpoint_path: str | os.PathLike | None = None,
) -> TrainReport:
    """Train a band network on a training bank, keeping the epoch that scores best on a validation bank.

    The banks come from `generate_hedge_dataset` with the same settings and distinct seeds (`check_compatible`).
    The untrained network, a constant band, is scored first as epoch 0, so training never returns a network that
    hedges worse than that band on validation.

    Args:
        train_path (str | os.PathLike): the training bank.
        valid_path (str | os.PathLike): the validation bank.
        config (HedgeTrainConfig): the run's settings.
        checkpoint_path (str | os.PathLike | None): where to save the best network each time it improves
            (`BandNetwork.save`, with the config as `to_dict` and the training bank's settings as extras). None saves
            nothing. The config is rebuilt with `HedgeTrainConfig.from_dict`.

    Returns:
        TrainReport: the best network and the history.

    Raises:
        ValueError: if a bank is not a hedge bank, the banks do not belong together, the validation score is never
            finite, or a checkpoint is asked for and the config's settlement cannot be saved (`settlement_name`).
    """
    # before any work: a config that cannot be saved fails here, not after the first epoch
    saved_config = None if checkpoint_path is None else config.to_dict()
    train_data = HedgeDataset(train_path)
    valid_data = HedgeDataset(valid_path, reference=train_data.settings)
    model, half_width = _initial_network(train_data, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    batch_order = torch.Generator().manual_seed(config.seed)
    recent_norms = deque(maxlen=GUARD_WINDOW)

    history = []
    # The untrained network is the fallback even when its score is not finite: any finite epoch then replaces it.
    best_score, best_epoch = math.inf, 0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    bar = tqdm(total=config.epochs, desc="Training hedger", unit="epoch")
    for epoch in range(config.epochs + 1):
        stats = EpochStats()
        if epoch > 0:
            order = torch.randperm(len(train_data), generator=batch_order)
            stats = _train_epoch(model, train_data, config, optimizer, order, recent_norms)
        entry = {"epoch": epoch, **stats.summary(), **_validate(model, valid_data, config)}
        history.append(entry)

        if entry["valid_score"] < best_score:
            best_score, best_epoch = entry["valid_score"], epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if checkpoint_path is not None:
                model.save(checkpoint_path, config=saved_config, bank_settings=train_data.settings)

        postfix = {"train": f"{entry['train_loss']:.4f}", "valid": f"{entry['valid_score']:.4f}", "best": best_epoch}
        if stats.zero_grad_steps:
            postfix["warning"] = f"{stats.zero_grad_steps} zero-gradient steps"
        bar.set_postfix(postfix)
        bar.update(epoch > 0)
    bar.close()

    if not math.isfinite(best_score):
        raise ValueError("the validation score was never finite: training diverged (try a lower lr)")
    model.load_state_dict(best_state)
    return TrainReport(model, history, best_epoch, half_width)
