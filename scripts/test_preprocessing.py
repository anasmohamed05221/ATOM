"""Focused checks for training-only distance filling. Run with unittest."""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from scripts.preprocessing import RouteDistanceImputer, make_preprocessor


def rows(distances, destinations):
    return pd.DataFrame({
        'startingAirport': ['AAA'] * len(distances),
        'destinationAirport': destinations,
        'totalTravelDistance': distances,
    })


class RouteDistanceImputerTests(unittest.TestCase):
    def test_validation_values_do_not_change_training_estimate(self):
        train = rows([100., 120., 500.], ['BBB', 'BBB', 'CCC'])
        validation = rows([np.nan, 999.], ['BBB', 'BBB'])
        original = validation.copy()
        imputer = RouteDistanceImputer().fit(train)
        result = imputer.transform(validation)
        self.assertEqual(result['totalTravelDistance'].tolist(), [110., 999.])
        pd.testing.assert_frame_equal(validation, original)

    def test_unseen_or_all_missing_route_uses_only_training_fallback(self):
        train = rows([100., 120., 500., np.nan], ['BBB', 'BBB', 'CCC', 'DDD'])
        validation = rows([np.nan, np.nan], ['DDD', 'EEE'])
        result = RouteDistanceImputer().fit(train).transform(validation)
        self.assertEqual(result['totalTravelDistance'].tolist(), [120., 120.])

    def test_cloned_pipeline_refits_statistics_for_each_training_fold(self):
        pipeline = Pipeline([('distance', RouteDistanceImputer())])
        first = clone(pipeline).fit(rows([100., 120.], ['BBB', 'BBB']))
        second = clone(pipeline).fit(rows([300., 500.], ['BBB', 'BBB']))
        missing = rows([np.nan], ['BBB'])
        self.assertEqual(first.transform(missing)['totalTravelDistance'].iloc[0], 110.)
        self.assertEqual(second.transform(missing)['totalTravelDistance'].iloc[0], 400.)

    def test_all_missing_training_distances_cannot_define_a_fallback(self):
        with self.assertRaises(ValueError):
            RouteDistanceImputer().fit(rows([np.nan], ['BBB']))


class EncodingTests(unittest.TestCase):
    def training_rows(self):
        return pd.DataFrame({
            'startingAirport': ['AAA', 'AAA'],
            'destinationAirport': ['BBB', 'BBB'],
            'airline': ['Delta||American', 'American||Delta'],
            'flight_month': ['5', '6'],
            'totalTravelDistance': [100., 120.],
            'seatsRemaining': [3, 3],
            'days_left': [10, 10],
            'duration_min': [90., 90.],
            'elapsedDays': [0, 1],
            'isNonStop': [False, False],
            'isBasicEconomy': [True, True],
            'isRefundable': [False, True],
        })

    def test_airline_order_and_airport_roles_have_distinct_indicators(self):
        pipeline = make_preprocessor().fit(self.training_rows())
        probe = self.training_rows()
        probe.loc[1, 'flight_month'] = '5'
        encoded = pipeline.transform(probe).toarray()
        names = list(pipeline.get_feature_names_out())
        first = names.index('categories__airline_Delta||American')
        second = names.index('categories__airline_American||Delta')
        np.testing.assert_array_equal(encoded[:, [first, second]], [[1, 0], [0, 1]])
        self.assertIn('categories__startingAirport_AAA', names)
        self.assertIn('categories__destinationAirport_BBB', names)
        np.testing.assert_array_equal(encoded[:, -3:], [[0, 1, 0], [0, 1, 1]])

    def test_unknown_categories_do_not_expand_training_vocabulary(self):
        pipeline = make_preprocessor().fit(self.training_rows())
        encoder = pipeline.named_steps['columns'].named_transformers_['categories']
        before = [values.copy() for values in encoder.categories_]
        probe = self.training_rows().iloc[[0]].copy()
        probe['airline'] = 'New Airline'
        probe['flight_month'] = '12'
        probe['totalTravelDistance'] = np.nan
        encoded = pipeline.transform(probe).toarray()
        self.assertTrue(np.isfinite(encoded).all())
        self.assertEqual(encoded.shape[1], len(pipeline.get_feature_names_out()))
        for old, current in zip(before, encoder.categories_):
            np.testing.assert_array_equal(old, current)
        names = list(pipeline.get_feature_names_out())
        unknown_blocks = [i for i, name in enumerate(names)
                          if name.startswith(('categories__airline_', 'categories__flight_month_'))]
        self.assertEqual(encoded[0, unknown_blocks].sum(), 0.)
        self.assertEqual(encoded[0, names.index('numeric__totalTravelDistance')], 110.)

    def test_scaling_uses_training_statistics_and_preserves_indicator_blocks(self):
        train = self.training_rows()
        scaled = make_preprocessor(scale_numeric=True).fit(train)
        unscaled = make_preprocessor().fit(train)
        scaler = scaled.named_steps['columns'].named_transformers_['numeric']
        means_before = scaler.mean_.copy()
        scales_before = scaler.scale_.copy()
        names = list(scaled.get_feature_names_out())
        distance_position = names.index('numeric__totalTravelDistance')
        training_encoded = scaled.transform(train).toarray()
        np.testing.assert_allclose(training_encoded[:, distance_position], [-1., 1.])
        probe = train.iloc[[0]].copy()
        probe['totalTravelDistance'] = 999.
        result = scaled.transform(probe).toarray()
        self.assertAlmostEqual(result[0, distance_position], (999. - 110.) / 10.)
        np.testing.assert_array_equal(scaler.mean_, means_before)
        np.testing.assert_array_equal(scaler.scale_, scales_before)
        indicator_positions = [i for i, name in enumerate(names)
                               if not name.startswith('numeric__')]
        np.testing.assert_array_equal(
            result[:, indicator_positions],
            unscaled.transform(probe).toarray()[:, indicator_positions],
        )

    def test_dense_option_matches_sparse_values(self):
        train = self.training_rows()
        dense = make_preprocessor(dense=True).fit(train)
        sparse_version = make_preprocessor().fit(train)
        result = dense.transform(train)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, sparse_version.transform(train).toarray())
        self.assertEqual(list(dense.get_feature_names_out()),
                         list(sparse_version.get_feature_names_out()))

    def test_exclude_drops_only_the_named_input(self):
        train = self.training_rows()
        full = make_preprocessor().fit(train)
        without = make_preprocessor(exclude=('seatsRemaining',)).fit(train)
        full_names = list(full.get_feature_names_out())
        without_names = list(without.get_feature_names_out())
        self.assertNotIn('numeric__seatsRemaining', without_names)
        self.assertEqual(without_names, [n for n in full_names if n != 'numeric__seatsRemaining'])


if __name__ == '__main__':
    unittest.main()
