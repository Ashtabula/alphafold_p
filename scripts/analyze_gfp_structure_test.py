"""Orientation regressions for the previously incorrect parallel bridge test."""
import numpy as np
from scripts.analyze_gfp_structure import bridge_kind


def test_bridge_donor_acceptor_orientation():
  for bonds, expected in [
      ([(3, 6), (6, 1)], 'parallel'),
      ([(7, 2), (2, 5)], 'parallel'),
      ([(3, 5), (7, 1)], 'antiparallel'),
      ([(6, 2), (2, 6)], 'antiparallel'),
      ([(1, 6), (6, 3)], None),
      ([(5, 2), (2, 7)], None)]:
    hb = np.zeros((9, 9), bool)
    for donor, acceptor in bonds:
      hb[donor, acceptor] = True
    assert bridge_kind(hb, 2, 6) == expected
