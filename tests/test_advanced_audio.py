import unittest
import numpy as np
from src.audio.advanced import events,event_features,spectral_features,fixture,noisy
class AdvancedTests(unittest.TestCase):
    def test_count(self):
        a=event_features(fixture(),48000)
        self.assertEqual(a['pulse_count'],4)
        self.assertAlmostEqual(a['mean_onset_interval_s'],.2,places=3)
        self.assertLess(abs(a['mean_duration_s']-.02),.002)
    def test_silence(self):
        a=event_features(np.zeros(48000),48000)
        self.assertEqual(a['pulse_count'],0)
        self.assertTrue(np.isnan(a['mean_duration_s']))
    def test_spectrum(self):
        a=spectral_features(fixture(),48000)
        self.assertEqual(len(a),30)
        self.assertTrue(all(np.isfinite(list(a.values()))))
        self.assertGreater(a['power_3000_6000_hz'],a['power_1000_3000_hz'])
    def test_noise(self):
        x=fixture(); y=noisy(x,10)
        self.assertAlmostEqual(10*np.log10(np.mean(x*x)/np.mean((y-x)**2)),10)
    def test_invalid(self):
        with self.assertRaises(ValueError): events([np.nan],48000)
