import unittest
import numpy as np
from src.audio.adaptive import adaptive_events,compare
from src.audio.advanced import fixture
class AdaptiveTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(len(adaptive_events(fixture(),48000)[0]),4)
    def test_silence(self):
        spans,_,th=adaptive_events(np.zeros(48000),48000)
        self.assertEqual(len(spans),0)
        self.assertEqual(th,.005)
    def test_comparison(self):
        rows=compare()
        self.assertEqual(len(rows),306)
        for r in rows:
            self.assertEqual(r['tp']+r['fn'],0 if r['kind']=='noise_only' else 4)
