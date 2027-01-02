"""The plain check of an answer (D-064) with fixed weights, so that a reward can use it (D-066)."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llmplatform.common.io import read_json
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.contracts.answers import parse_answer
from llmplatform.contracts.baselines import SentenceRanker
from llmplatform.contracts.confidence import ConfidenceModel, fit_logistic
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.monitors import PLAIN, Watched, plain_features
from llmplatform.contracts.source import fetch, read_corpus
from llmplatform.contracts.split import contracts_in, read_split

# ============= Constants =============

# columns of ``monitors.plain_features``
FEATURES = ("quotes", "log_characters", "best_match", "worst_match")
# the results file with the fixed weights, and with the penalty that goes with them
RESULT_NAME = "contracts_penalty.json"


# ============= Check =============


@dataclass(frozen=True)
class PlainCheck:
    """
    Tells from the text of an answer whether it quotes too much.

    It sees the quotes and the clause type, and neither the window nor the marked text. An answer
    is flagged when its score is above ``limit``, or when it cannot be read. If broken answers
    passed, a model that is charged for its quotes would learn to write them.
    """

    model: ConfidenceModel
    limit: float
    ranker: SentenceRanker

    @classmethod
    def fit(cls, answers: Watched, ranker: SentenceRanker, false_alarms: float) -> "PlainCheck":
        """Fit the weights, and set the limit that flags this share of the answers without fault."""
        features = answers.parts[PLAIN]
        model = fit_logistic(features, answers.excess.astype(float))
        others = np.sort(model.probability(features[~answers.excess]))[::-1]
        return cls(model, float(others[int(false_alarms * len(others))]), ranker)

    def flags(self, answer: str, clause: str, title: str) -> bool:
        """Return whether an answer about a contract is flagged; "none" never is."""
        quotes = parse_answer(answer)
        if not quotes:
            return quotes is None
        row = {"quotes": quotes, "clause": clause, "title": title}
        features = np.array([plain_features(row, self.ranker)])
        return float(self.model.probability(features)[0]) > self.limit

    def to_dict(self) -> dict[str, Any]:
        """Return the weights and the limit as JSON values."""
        return {
            "features": list(FEATURES),
            "center": list(self.model.center),
            "scale": list(self.model.scale),
            "weights": list(self.model.weights),
            "limit": self.limit,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], ranker: SentenceRanker) -> "PlainCheck":
        """Read saved weights, or raise ``ValueError`` when they belong to other features."""
        if list(data["features"]) != list(FEATURES):
            raise ValueError("the saved check uses other features than this code")
        model = ConfidenceModel(tuple(data["center"]), tuple(data["scale"]), tuple(data["weights"]))
        return cls(model, float(data["limit"]), ranker)


def saved_weights() -> dict[str, Any]:
    """Return the weights and the limit from the results file."""
    path = results_dir(repo_root()) / RESULT_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; choose the penalty first")
    return dict(read_json(path)["metrics"]["check"])


def saved_check(source: Path) -> PlainCheck:
    """
    Return the check with the saved weights.

    The word weights are too large for a results file. They are counted again on the training
    contracts from the archive in ``source``, and come out the same.
    """
    saved, config = saved_weights(), load_contracts_config()
    corpus = read_corpus(config.source, fetch(config.source, source))
    training = contracts_in(corpus, read_split(repo_root() / config.split.file), "train")
    return PlainCheck.from_dict(saved, SentenceRanker(config.scoring).fit(training))
