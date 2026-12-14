import _paths  # support direct execution and unittest discovery
import unittest
from action_verifier_v61 import resolve_temporal


def q(rise,first,last,oid=1,hand=9):
    return dict(vertical_rise=rise,first_frame=first,last_frame=last,object_track=oid,hand=hand)


def decide(evidence,decision='uncertain',reason='insufficient or conflicting observed trajectories'):
    return resolve_temporal(dict(decision=decision,reason=reason,evidence=evidence),30)['decision']


class Tests(unittest.TestCase):
    def test_lift_place(self): self.assertEqual(decide([q(1,10,40),q(-.5,40,60)]),'lift_supported')
    def test_reverse(self): self.assertEqual(decide([q(-1,10,40),q(.5,40,60)]),'uncertain')
    def test_overlap(self): self.assertEqual(decide([q(1,10,45),q(-.5,40,60)]),'uncertain')
    def test_different_objects(self): self.assertEqual(decide([q(1,10,40),q(-.5,40,60,2)]),'uncertain')
    def test_different_hands(self): self.assertEqual(decide([q(1,10,40),q(-.5,40,60,hand=10)]),'uncertain')
    def test_gap(self): self.assertEqual(decide([q(1,10,40),q(-.5,70,90)]),'uncertain')
    def test_empty(self): self.assertEqual(decide([]),'uncertain')
    def test_shared(self): self.assertEqual(decide([q(1,10,40),q(-.5,40,60)],reason='shared object assignment ambiguous'),'uncertain')
    def test_unchanged(self): self.assertEqual(decide([q(-1,10,40)],'lowering_supported'),'lowering_supported')
if __name__=='__main__': unittest.main()
