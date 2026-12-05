import unittest

import numpy as np
import pandas as pd

from scripts.common import (
    encode_attack_labels,
    fit_attack_encoder,
    prepare_features,
)


class PreprocessingTests(unittest.TestCase):
    def test_fit_imputes_missing_and_infinite_then_scales(self):
        train = pd.DataFrame({
            "duration": [1.0, np.nan, 3.0, np.inf],
            "bytes": [10.0, 20.0, -np.inf, 40.0],
            "Label": [0, 0, 1, 1],
            "Attack": ["Benign", "Benign", "DoS", "DoS"],
        })

        transformed, preprocessor = prepare_features(train, fit=True)

        self.assertEqual(list(transformed.columns), ["duration", "bytes"])
        self.assertTrue(np.isfinite(transformed.to_numpy()).all())
        self.assertTrue(np.all(transformed.to_numpy() >= 0))
        self.assertTrue(np.all(transformed.to_numpy() <= 1))
        # Median duration is 2; after scaling [1, 2, 3, 2] -> [0, .5, 1, .5].
        np.testing.assert_allclose(transformed["duration"], [0.0, 0.5, 1.0, 0.5])

    def test_transform_reuses_train_statistics_and_column_order(self):
        train = pd.DataFrame({"a": [0.0, 10.0], "b": [2.0, 4.0]})
        _, fitted = prepare_features(train, fit=True)
        test = pd.DataFrame({"b": [100.0], "a": [20.0]})

        transformed, same_pipeline = prepare_features(
            test, preprocessor=fitted, columns=["a", "b"]
        )

        self.assertIs(same_pipeline, fitted)
        np.testing.assert_allclose(transformed.iloc[0].to_numpy(), [2.0, 49.0])

    def test_keeps_all_missing_feature(self):
        train = pd.DataFrame({"empty": [np.nan, np.inf], "varying": [2.0, 4.0]})
        transformed, _ = prepare_features(train, fit=True)

        self.assertEqual(list(transformed.columns), ["empty", "varying"])
        self.assertTrue(np.isfinite(transformed.to_numpy()).all())
        np.testing.assert_allclose(transformed["empty"], [0.0, 0.0])

    def test_attack_encoder_uses_train_classes(self):
        train = pd.Series(["Benign", "DoS", "Benign"], name="Attack")
        encoder = fit_attack_encoder(train)
        encoded = encode_attack_labels(pd.Series(["DoS", "Benign"], name="Attack"), encoder)

        self.assertEqual(encoder.classes_.tolist(), ["Benign", "DoS"])
        self.assertEqual(encoded.tolist(), [1, 0])

    def test_unseen_attack_class_is_rejected(self):
        encoder = fit_attack_encoder(pd.Series(["Benign", "DoS"]))
        with self.assertRaises(ValueError):
            encode_attack_labels(pd.Series(["Worms"]), encoder)

    def test_requires_fit_or_fitted_preprocessor(self):
        with self.assertRaises(ValueError):
            prepare_features(pd.DataFrame({"x": [1.0]}))


if __name__ == "__main__":
    unittest.main()
