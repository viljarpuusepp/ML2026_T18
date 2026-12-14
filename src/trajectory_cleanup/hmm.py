"""A supervised two-state HMM with Gaussian naive-Bayes emissions."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def sequence_slices(groups):
    """Split contiguous records by trajectory; reject disjoint repeated IDs."""
    groups = np.asarray(groups)
    if len(groups) == 0:
        return []
    boundaries = np.r_[0, np.flatnonzero(
        groups[1:] != groups[:-1]) + 1, len(groups)]
    ids = groups[boundaries[:-1]]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Each trajectory must occupy one contiguous block")
    return [slice(int(a), int(b)) for a, b in zip(boundaries[:-1], boundaries[1:])]


def infer_sequence(log_emission, initial, transition):
    """Return P(suspicious|entire sequence) and the Viterbi path in log space."""
    emission = np.asarray(log_emission, dtype=float)
    if emission.ndim != 2 or emission.shape[1] != 2 or not len(emission):
        raise ValueError("Expected a non-empty n-by-2 emission array")
    if not np.isfinite(emission).all():
        raise ValueError("Non-finite emission likelihood")
    pi = np.log(initial)
    trans = np.log(transition)
    n = len(emission)
    forward = np.empty((n, 2), dtype=float)
    backward = np.zeros((n, 2), dtype=float)
    choices = np.zeros((n, 2), dtype=np.int8)
    forward[0] = pi + emission[0]
    forward[0] -= np.logaddexp(forward[0, 0], forward[0, 1])
    viterbi = pi + emission[0]
    for i in range(1, n):
        f = forward[i - 1]
        forward[i, 0] = emission[i, 0] + np.logaddexp(
            f[0] + trans[0, 0], f[1] + trans[1, 0],
        )
        forward[i, 1] = emission[i, 1] + np.logaddexp(
            f[0] + trans[0, 1], f[1] + trans[1, 1],
        )
        forward[i] -= np.logaddexp(forward[i, 0], forward[i, 1])
        a = viterbi[:, None] + trans
        choices[i] = np.argmax(a, axis=0)
        viterbi = emission[i] + np.max(a, axis=0)
        viterbi -= np.max(viterbi)
    for i in range(n - 2, -1, -1):
        b = emission[i + 1] + backward[i + 1]
        backward[i, 0] = np.logaddexp(trans[0, 0] + b[0], trans[0, 1] + b[1])
        backward[i, 1] = np.logaddexp(trans[1, 0] + b[0], trans[1, 1] + b[1])
        backward[i] -= np.logaddexp(backward[i, 0], backward[i, 1])
    posterior = forward + backward
    posterior -= np.logaddexp(posterior[:, 0], posterior[:, 1])[:, None]
    states = np.empty(n, dtype=bool)
    states[-1] = bool(np.argmax(viterbi))
    for i in range(n - 2, -1, -1):
        states[i] = bool(choices[i + 1, int(states[i + 1])])
    return np.exp(posterior[:, 1]), states


class SupervisedTrajectoryHMM:
    """Learn observed v5 states, initial probabilities and transitions from labels."""

    def __init__(self, pseudocount=1.0, variance_smoothing=0.0001):
        if pseudocount <= 0 or variance_smoothing <= 0:
            raise ValueError("HMM smoothing parameters must be positive")
        self.pseudocount = float(pseudocount)
        self.preprocessor = Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(
                        strategy="median", add_indicator=True, keep_empty_features=True,
                    ),
                ),
                ("scale", RobustScaler()),
            ],
        )
        self.emission = GaussianNB(var_smoothing=variance_smoothing)

    def fit(self, x, row_episode, labels, groups):
        labels = np.asarray(labels, dtype=bool)
        if len(labels) != len(row_episode) or len(labels) != len(groups):
            raise ValueError("Training rows, labels and groups must align")
        if len(np.unique(labels)) != 2:
            raise ValueError("Training data must contain both labeled states")
        initial = np.full(2, self.pseudocount, dtype=float)
        transition = np.full((2, 2), self.pseudocount, dtype=float)
        for span in sequence_slices(groups):
            states = labels[span].astype(int)
            initial[states[0]] += 1
            np.add.at(transition, (states[:-1], states[1:]), 1)
        self.initial_counts_ = initial
        self.transition_counts_ = transition
        self.initial_ = initial / initial.sum()
        self.transition_ = transition / transition.sum(axis=1, keepdims=True)
        z = self.preprocessor.fit_transform(x[row_episode])
        self.emission.fit(z, labels)
        return self

    def predict(self, x, row_episode, groups):
        episodes, inverse = np.unique(row_episode, return_inverse=True)
        z = self.preprocessor.transform(x[episodes])
        # Remove the class prior to recover emission log likelihood up to a
        # shared per-record constant, which cancels during HMM inference.
        baseline_log = self.emission.predict_log_proba(z)
        emission_log = baseline_log - np.log(self.emission.class_prior_)
        baseline = np.exp(baseline_log[:, 1])[inverse]
        log_rows = emission_log[inverse]
        posterior = np.empty(len(row_episode), dtype=float)
        viterbi = np.empty(len(row_episode), dtype=bool)
        for span in sequence_slices(groups):
            posterior[span], viterbi[span] = infer_sequence(
                log_rows[span], self.initial_, self.transition_,
            )
        return posterior, viterbi, baseline
