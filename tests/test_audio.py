import unittest
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from src.audio.pipeline import read_audio, segment, features

class AudioTests(unittest.TestCase):
    def setUp(self):
        self.fs = 48000
        self.t = np.arange(self.fs * 3) / self.fs
        self.x = .5 * np.sin(2*np.pi*4000*self.t)
    def test_tone(self):
        a = features(self.x,self.fs)
        self.assertAlmostEqual(a['rms'],.5/np.sqrt(2),places=6)
        self.assertAlmostEqual(a['peak'],.5,places=6)
        self.assertLess(abs(a['dominant_hz']-4000),self.fs/4096)
    def test_silence(self):
        a=features(np.zeros(self.fs),self.fs)
        self.assertEqual(a['rms'],0)
        self.assertTrue(np.isnan(a['dominant_hz']))
    def test_windows(self):
        self.assertEqual(len(list(segment(self.x,self.fs))),3)
        self.assertEqual(len(list(segment(self.x,self.fs,1,.5))),5)
    def test_pcm(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tone.wav'
            wavfile.write(p,self.fs,np.round(self.x*32768).astype(np.int16))
            fs,x=read_audio(p)
            self.assertEqual(fs,self.fs)
            np.testing.assert_allclose(x,self.x,atol=1/32768)
    def test_channel(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'stereo.wav'
            wavfile.write(p,self.fs,np.column_stack([self.x,np.zeros_like(self.x)]).astype(np.float32))
            with self.assertRaises(ValueError): read_audio(p)
            self.assertEqual(features(read_audio(p,1)[1],self.fs)['rms'],0)
    def test_attenuation(self):
        self.assertAlmostEqual(features(self.x*.25,self.fs)['rms']/features(self.x,self.fs)['rms'],.25)
    def test_invalid(self):
        with self.assertRaises(ValueError): features(np.array([0,np.nan]),self.fs)

if __name__=='__main__': unittest.main()
