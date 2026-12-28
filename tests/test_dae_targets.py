"""Run from the repository root with PYTHONPATH=src python -m unittest discover -s tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from DataML_DAE import generateData
from libDataML import Normalizer


class TestDaeTargets(unittest.TestCase):
    def test_inverse_keeps_unnormalized_labels(self):
        data = np.array([[0, 1], [11, 5], [23, 9]], dtype=float)
        norm = Normalizer(data, SimpleNamespace(normalizeLabel=False, norm_file=None))
        rows = norm.transform(data)[1:]
        np.testing.assert_array_equal(norm.transform_inverse(rows), data[1:])
        np.testing.assert_array_equal(norm.transform_inverse(rows[0]), data[1])

    def test_only_continuous_features_are_reconstructed(self):
        # Header, then target, discrete feature and continuous feature.
        # The first target would lose precision in the model's float32 input.
        data = np.array([[0, 1, 2], [16777217, 2, 1], [7, 4, 3],
                         [11, 2, 5], [12, 4, 7]], dtype=float)

        def reconstruct(seeds, training):
            return np.zeros_like(seeds)

        expected = data[[1, 2, 3, 4, 4, 1]]
        # The reconstructed zero becomes 1 after inverse normalization, or
        # 2.5 when 0.25 of noise is added before restoring the [1, 7] range.
        cases = [(False, False, False, 0), (True, True, True, 2.5), (True, False, False, 1)]
        for normalize, labels, noise, feature in cases:
            with self.subTest(normalize=normalize, normalizeLabel=labels):
                conf = SimpleNamespace(normalize=normalize, normalizeLabel=labels,
                                       norm_file=None, discreteThreshold=2,
                                       percNoiseDistrMax=0, postGenerationNoise=noise,
                                       postGenerationNoiseMax=0.25)
                norm = Normalizer(data, conf)
                matrix = norm.transform(data) if normalize else data.copy()
                with patch("numpy.random.choice", return_value=np.array([3, 0])), \
                     patch("numpy.random.normal", return_value=np.full_like(expected, 0.25)):
                    result = generateData(conf, reconstruct, matrix[1:], matrix, norm)

                np.testing.assert_array_equal(result[:, :2], expected[:, :2])
                np.testing.assert_array_equal(result[:, 2], feature)
