"""The comparison of GRPO rewards: its runs, their settings, and what is left to do."""

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.paths import repo_root
from llmplatform.contracts.config import TrainingSection
from llmplatform.contracts.examples import prompt_mix
from llmplatform.contracts.exploitation import RewardRule
from llmplatform.train.config import GrpoSection, TrainConfig, load_train_config

# ============= Constants =============

CONFIG_RELPATH = "configs/contracts/rewards.yaml"
# what a run was made from, in its folder
INPUTS_FILENAME = "run_inputs.json"


# ============= Config =============


class StartModel(BaseModel):
    """The model that every run starts from, by its registry name and by its answers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    system: str


class RewardRun(BaseModel):
    """A run with its training config and seed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run: str
    stage: str
    seed: int


class RewardsConfig(ConfigModel):
    """Contents of ``configs/contracts/rewards.yaml``."""

    start: StartModel
    settings: list[str]
    runs: list[RewardRun]
    earlier: RewardRun
    later: RewardRun
    rewards: dict[str, str]
    purposes: dict[str, str]
    guards: list[str]

    @model_validator(mode="after")
    def _check(self) -> "RewardsConfig":
        stages = {item.stage for item in self.every_run}
        if missing := stages - set(self.rewards.values()):
            raise ValueError(f"no reward has a name for {sorted(missing)}")
        if unknown := self.purposes.keys() - self.rewards.keys():
            raise ValueError(f"purposes of unknown rewards: {sorted(unknown)}")
        return self

    @property
    def every_run(self) -> list[RewardRun]:
        """Return all runs, also those that are not submitted with the comparison."""
        return [self.earlier, *self.runs, self.later]

    def find(self, name: str) -> RewardRun:
        """Return a run by its name, or raise ``KeyError``."""
        return {item.run: item for item in self.every_run}[name]

    def reward_of(self, item: RewardRun) -> str:
        """Return the name of the reward that a run is trained on."""
        return next(name for name, stage in self.rewards.items() if stage == item.stage)

    def overrides(self, item: RewardRun) -> list[str]:
        """Return the settings in which a run differs from the config of its stage."""
        return [*self.settings, f"seed={item.seed}"]


def load_rewards_config(path: str | Path | None = None) -> RewardsConfig:
    """Load the settings of the comparison."""
    return load_config(path or repo_root() / CONFIG_RELPATH, RewardsConfig)


# ============= Stages =============


def stage_config(stage: str, overrides: list[str] | None = None) -> TrainConfig:
    """Return the training config of a stage."""
    return load_train_config(repo_root() / "configs" / "train" / f"{stage}.yaml", overrides)


def grpo_section(stage: str) -> GrpoSection:
    """Return the GRPO settings of a stage."""
    section = stage_config(stage).grpo
    if section is None:
        raise ValueError(f"{stage} is no GRPO stage")
    return section


def reward_rules(settings: RewardsConfig, training: TrainingSection) -> dict[str, RewardRule]:
    """Return every reward by name, with how its prompts are drawn."""
    rules = {}
    for name, stage in settings.rewards.items():
        section = grpo_section(stage)
        mix = prompt_mix(stage_config(stage).data.file, training)
        rules[name] = RewardRule(section.reward, section.present_weight, mix, section.penalty)
    return rules


# ============= Jobs =============


def open_runs(
    settings: RewardsConfig, has_report: Callable[[str], bool]
) -> list[tuple[str, RewardRun]]:
    """
    Return the runs without a report, in order.

    Each comes with ``run`` for the first seed of a stage and ``seed`` for a further one, which
    waits until the first ones have ended well.
    """
    seen: set[str] = set()
    work = []
    for item in settings.runs:
        kind = "seed" if item.stage in seen else "run"
        seen.add(item.stage)
        if not has_report(item.run):
            work.append((kind, item))
    return work
