#!/usr/bin/env python3
"""Focused tests for RM75 robot semantics, without torch/OpenPI dependencies."""
import unittest
import numpy as np
from rm75_contract import CAMERA_MAP, RM75Inputs, RM75Outputs, STATE_INDICES, ZERO_STATE_INDICES, encode_actions


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.state = np.arange(56, dtype=np.float32) + 10
        self.state[list(ZERO_STATE_INDICES)] = 0
        self.action = np.tile(self.state[:13], (50, 1))
        self.action[:, :7] += np.arange(50, dtype=np.float32)[:, None] / 10
        self.action[:, 7] += 3

    def test_delta_reference_and_inverse(self):
        encoded = encode_actions(self.action, self.state)
        np.testing.assert_allclose(encoded[:, :7], np.broadcast_to(np.arange(50)[:, None] / 10, (50, 7)), atol=2e-6)
        np.testing.assert_array_equal(encoded[:, 7], self.action[:, 7])
        result = RM75Outputs()({'actions': np.pad(encoded, ((0, 0), (0, 19))),
                                'state': np.pad(self.state[list(STATE_INDICES)], (0, 3))})
        np.testing.assert_allclose(result['actions'], self.action, atol=2e-6)
        np.testing.assert_array_equal(self.action[0, :7], self.state[:7])

    def test_camera_and_prompt_mapping(self):
        sample = {'observation.state': self.state, 'action': self.action,
                  'prompt': 'Pull out the pin from the lower left.'}
        for index, key in enumerate(CAMERA_MAP.values()):
            sample[key] = np.full((3, 4, 5), index / 2, dtype=np.float32)
        result = RM75Inputs()(sample)
        self.assertEqual(result['state'].shape, (29,))
        self.assertEqual(result['actions'].shape, (50, 13))
        self.assertEqual(result['prompt'], sample['prompt'])
        for index, key in enumerate(CAMERA_MAP):
            self.assertEqual(result['image'][key].shape, (4, 5, 3))
            self.assertTrue(np.all(result['image'][key] == round(index * 255 / 2)))

    def test_reserved_output_channels(self):
        prediction = np.ones((50, 32), dtype=np.float32)
        result = RM75Outputs()({'actions': prediction, 'state': self.state[list(STATE_INDICES)]})['actions']
        np.testing.assert_array_equal(result[:, 8:13], 0)
        np.testing.assert_array_equal(result[:, 7], 1)

    def test_contract_rejects_new_nonzero_discarded_state(self):
        altered = self.state.copy()
        altered[8] = 1
        with self.assertRaises(ValueError):
            RM75Inputs()({'observation.state': altered})


if __name__ == '__main__':
    unittest.main()
