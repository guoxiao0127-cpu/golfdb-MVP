import unittest
import numpy as np
from club import bridge


class TrackingTests(unittest.TestCase):
    def test_short_gap_wraps_angle(self):
        hands = np.array([[10,10],[11,12],[12,14]])
        hits = {0:(np.array([0,11]),None),2:(np.array([2,13]),None)}
        path = bridge(hits,np.arange(3),30,hands)[0,2]
        np.testing.assert_allclose(path[[0,-1]],[hits[0][0],hits[2][0]])
        self.assertLess(path[len(path)//2,0],2)

    def test_skip_missing_or_implausible_tracks(self):
        hands = np.zeros((3,2))
        left = (np.array([1.,0.]),None)
        for hits,frames in [({},[0,1,2]),({0:left,1:left},[0,1,2]),
                            ({0:left,2:left},[0,1,8]),
                            ({0:left,2:(-left[0],None)},[0,1,2])]:
            self.assertFalse(bridge(hits,np.array(frames),30,hands))
