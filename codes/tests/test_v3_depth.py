"""Synthetic, stationary, aligned Z16 stacks. No camera or robot required."""
import json
import unittest

import numpy as np

from pinexp.v3.depth import measure


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.z = np.full((4,9,17), 500, dtype=np.uint16)
        self.z[:,1:4,7:10] = 520
        self.regions = dict(ring=dict(u=8,v=2,radius=1),
                            left_tip=dict(u=3,v=4,radius=1),
                            right_tip=dict(u=13,v=4,radius=1))
        self.k = np.array([[100,0,8],[0,100,4],[0,0,1]],dtype=np.uint16)
        self.limits = dict(min_frames=4, min_coverage=.8, min_depth_m=.2,
                           max_depth_m=.7, max_spread_m=.01, max_drift_m=.005)
        y,x = np.ogrid[:9,:17]
        self.masks = {key:(x-p['u'])**2+(y-p['v'])**2 <= 1
                      for key,p in self.regions.items()}

    def run_measure(self, **options):
        args = dict(z16=self.z, depth_scale_m=.001, K=self.k, regions=self.regions,
                    thresholds=self.limits, distortion=[0]*5)
        return measure(**{**args, **options})

    def reviewed(self):
        return self.run_measure(masks=self.masks, review_ref='synthetic/review')

    def test_no_inferred_identity(self):
        result = self.run_measure()
        self.assertIsNone(result['relative'])
        self.assertEqual(result['relative_reason'], 'missing_reviewed_masks')
        left = result['regions']['left_tip']
        np.testing.assert_allclose(left['xyz_m'],[-.025,0,.5])
        self.assertEqual(left['nonzero_counts'], [5]*4)
        self.assertEqual(left['coverage'],1)
        self.assertTrue(left['accepted'])
        del self.masks['ring']
        self.assertIsNone(self.reviewed()['relative'])

    def test_reviewed_relative(self):
        self.z.flags.writeable = False
        for mask in self.masks.values():
            mask.flags.writeable = False
        result = self.reviewed()
        self.assertFalse(result['motion_authorized'])
        self.assertIsNone(result['relative_reason'])
        np.testing.assert_allclose(result['relative']['midpoint_m'],[0,0,.5])
        np.testing.assert_allclose(result['relative']['ring_minus_midpoint_m'],
                                   [0,-.0104,.02])
        json.dumps(result,allow_nan=False)

    def test_missing(self):
        self.z[0,1,8] = 0
        ring = self.reviewed()['regions']['ring']
        self.assertEqual(ring['min_frame_coverage'],.8)
        self.assertTrue(ring['accepted'])
        self.z[0,2,7] = 0
        result = self.reviewed()
        self.assertIn('missing_depth', result['regions']['ring']['reasons'])
        self.assertIsNone(result['relative'])
        self.assertIsNone(result['regions']['ring']['xyz_m'])
        self.z.fill(0)
        result = self.reviewed()
        json.dumps(result,allow_nan=False)
        for key in ('median_m','spread_m','drift_m','xyz_m'):
            self.assertIsNone(result['regions']['ring'][key])

    def test_mixing_and_mask(self):
        self.z[2,1,8] = 650
        ring = self.reviewed()['regions']['ring']
        self.assertIn('mixed_depth',ring['reasons'])
        self.assertAlmostEqual(ring['median_m'],.52)
        self.masks['ring'][1,8] = False
        ring = self.reviewed()['regions']['ring']
        self.assertTrue(ring['accepted'])
        self.assertEqual(ring['region_pixels'],4)
        self.limits['min_pixels'] = 5
        self.assertIn('insufficient_region', self.reviewed()['regions']['ring']['reasons'])

    def test_sparse_separate_layer(self):
        self.z.fill(500)
        self.z[1,5,8] = 600
        result = self.run_measure(regions={'probe': dict(u=8,v=4,radius=3)})
        probe = result['regions']['probe']
        self.assertEqual(probe['spread_m'],0)
        self.assertIn('mixed_depth', probe['reasons'])

    def test_outliers_and_time(self):
        self.z[0] += 20
        result = self.reviewed()
        ring = result['regions']['ring']
        self.assertIn('unstable_depth',ring['reasons'])
        self.assertAlmostEqual(ring['drift_m'],.02)
        self.assertEqual(result['relative_reason'],'rejected_region')
        self.z.fill(800)
        self.assertIn('depth_out_of_range',self.reviewed()['regions']['ring']['reasons'])
        self.assertIn('insufficient_frames', self.run_measure(
            z16=self.z[:2])['regions']['ring']['reasons'])

    def test_overlap_and_missing_center(self):
        self.masks['left_tip'][2,8] = True
        self.assertEqual(self.reviewed()['relative_reason'],'overlapping_masks')
        self.masks['ring'][2,8] = False
        result = self.reviewed()
        self.assertIsNone(result['relative'])
        self.assertIn('pixel_outside_reviewed_mask',result['regions']['ring']['reasons'])

    def test_bad_inputs(self):
        skew = self.k.copy()
        skew[0,1] = 1
        for kwargs in [dict(z16=self.z.astype(np.int16)), dict(z16=self.z[0]),
                       dict(z16=self.z[:0]), dict(K=skew), dict(distortion=[0,.1]),
                       dict(depth_scale_m=0),dict(depth_scale_m=float('nan')),
                       dict(regions={'a':dict(u=0,v=0,radius=1)}),
                       dict(thresholds={**self.limits,'min_frames':1}),
                       dict(thresholds={**self.limits,'min_coverage':1.01}),
                       dict(masks=self.masks),dict(review_ref='unbound'),
                       dict(masks={'ring':self.z[0]},review_ref='synthetic'),
                       dict(masks={'ring':np.ones((8,9),bool)},review_ref='synthetic')]:
            with self.subTest(keys=list(kwargs)), self.assertRaises(ValueError):
                self.run_measure(**kwargs)
