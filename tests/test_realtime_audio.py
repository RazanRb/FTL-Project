import unittest
import numpy as np
from src.audio.realtime import AudioBuffer,BoundaryTracker,replay

class RealtimeTests(unittest.TestCase):
    def test_buffer(self):
        x=np.arange(100123,dtype=float); b=AudioBuffer(48000); out=[]
        for i in range(0,len(x),1237): out.extend(b.push(x[i:i+1237]))
        np.testing.assert_array_equal(np.concatenate([v for _,v in out]+[b.pending]),x)
        self.assertEqual([a for a,_ in out],[0,48000])
    def test_merge(self):
        t=BoundaryTracker()
        self.assertEqual(t.update(0,100,[(90,100)]),[])
        self.assertEqual(t.update(100,100,[(0,8),(20,30)]),[(90,108),(120,130)])
        self.assertEqual(t.finish(),[])
    def test_separate(self):
        t=BoundaryTracker()
        t.update(0,100,[(90,100)])
        self.assertEqual(t.update(100,100,[(2,8)]),[(90,100),(102,108)])
    def test_flush(self):
        t=BoundaryTracker();t.update(0,100,[(90,100)])
        self.assertEqual(t.finish(),[(90,100)])
    def test_crossing(self):
        fs=48000;x=np.zeros(2*fs)
        x[fs-480:fs+480]=.5*np.sin(2*np.pi*4000*np.arange(960)/fs)
        rows,raw,merged,counts=replay(x,fs)
        self.assertEqual(len(rows),2)
        self.assertEqual(len(raw),2)
        self.assertEqual(len(merged),1)
        self.assertEqual(counts,dict(received=96000,emitted=96000,tail=0))
