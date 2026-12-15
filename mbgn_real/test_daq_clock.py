"""Boundary and no-look-ahead tests. No files are read from the external drive."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path
import numpy as np
from source import PACK
sys.path.insert(0,str(PACK))
if sys.version_info[:2]==(3,8) and Path(sys.prefix).name=="pytorch":
    import torch
    sys.path.append(str(Path(sys.prefix).parent/"d2l/Lib/site-packages"))
from daq_clock import Clock, duration_clock, clock_reason
from native import compute

class TestClock(unittest.TestCase):
    def test_duration(self):
        t=["11_05_19_249","11_05_27_805","11_19_06_026"]
        c=duration_clock(t,t[0],t[-1],82601266,100000)
        self.assertEqual(list(c["stop"]),[0,854810,82601265])
        self.assertEqual(c["start"][1]+1,844811)
        self.assertAlmostEqual(c["samples"][1]/100000,8.548090033225405)
        with self.assertRaises(ValueError):
            duration_clock(t,"11_05_19_250",t[-1],82601266,100000)

    def test_marker(self):
        c=Clock(1,1000000,Fraction(100000),"unit").project(["00_00_00_900","00_00_01_200"],50001)
        self.assertFalse(c["usable"][0])
        self.assertEqual(c["stop"][1],20000)
        self.assertEqual(clock_reason(None,99),"missing_daq_clock")

    def test_causal(self):
        for n in [200001,200002]:
            t=["00_00_00_000","00_00_01_000","00_00_02_000"]
            c=duration_clock(t,t[0],t[-1],n,100000)
            dc=dict(signal_window_s=.1,waveform_samples=10000,max_image_gap_s=.2,
                    history_frames=16,warmup_s=7.5,thermal_taus_s=[.15,.35,.75,1.5],power_reference_w=12000)
            def features(value):
                a=np.full(n,300.)
                a[c["stop"][1]:]=value
                wave,power,heat,_=compute(a,np.full(n,40.),c,np.array([1]),dc)
                return wave,power[1],heat[1]
            for a,b in zip(features(1.),features(499.)):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_allclose(features(499.)[2],1.)

if __name__=="__main__":
    unittest.main()

