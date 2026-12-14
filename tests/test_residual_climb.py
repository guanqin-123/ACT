"""Soundness and lane identity of residual certificates imported into CLIMB."""
from fractions import Fraction
from itertools import product
from types import SimpleNamespace
import unittest
import torch

from act.back_end.bab.climb_residual import _strict, lifted_bound, transfer, ResidualCores
from act.back_end.bab.substitution import Prefix, search
from act.back_end.bab.tight_dual import ColumnCut
from act.back_end.bab.node import SubproblemBatch
from act.back_end.core import Bounds
from tests.test_column_audit import _network
from tests import test_row_climb
from tests.test_substitution_bounds import _chain


class TestResidual(unittest.TestCase):
    def test_shift_and_lift_vs_every_completion(self):
        generator = torch.Generator().manual_seed(315)
        for seed in range(24):
            basis, order, grid = _network(seed)
            for depth in range(len(order)+1):
                p = Prefix.make(basis,depth)
                cut = ColumnCut.make(basis,depth,3)
                signs = torch.tensor(list(product((False,True),repeat=depth)),dtype=torch.bool)
                q = torch.randn(signs.shape,generator=generator,dtype=torch.double)
                value = cut.shifted(p,signs,q,steps=2,damping=1.,rounds=1)
                keep = torch.rand(signs.shape,generator=generator) < .5
                lifted = lifted_bound(p,cut,signs,q,keep)
                for j, (active, mask) in enumerate(zip(signs.tolist(),keep.tolist())):
                    for z, exact in grid:
                        match = [(1 if on else -1)*z[t]>=0 for t,on in zip(order,active)]
                        if all(match):
                            self.assertLessEqual(Fraction(float(value[j])),exact)
                        if all(m or not k for m,k in zip(match,mask)):
                            self.assertLessEqual(Fraction(float(lifted[j])),exact)
            threshold = torch.tensor(float(min(v for _,v in grid)),dtype=torch.double)
            ok, _ = search(basis,threshold,float('inf'),column_cuts=True,shifted=True)
            self.assertFalse(ok)

    def test_invalid_and_tied_proposals(self):
        p = Prefix.make(_chain(),3)
        q = torch.zeros(4,3,dtype=torch.double)
        signs = q.bool()
        threshold = torch.tensor(0., dtype=torch.float32)
        invalid = torch.tensor([0.,1e-6,torch.nan,torch.inf],dtype=torch.double)
        self.assertFalse(_strict(invalid,threshold).any())
        cores=ResidualCores()
        cores.learn(p,None,signs,q,invalid,threshold,torch.arange(1,4))
        self.assertIsNone(cores.bank)
        with self.assertRaises(ValueError):
            lifted_bound(p,None,signs[:,:1],q,signs[:,:1])
        v,_ = p.bound(signs,q)
        candidate,_ = transfer(p,signs,v,q,0.,1.e-5)
        torch.testing.assert_close(candidate,v)

    def test_row_scoped_early_discharge(self):
        fixture = test_row_climb.TestRowLibrary()
        fixture.setUp()
        bank = fixture.bank
        bank.import_residual({2:SimpleNamespace(bank=torch.tensor([[1,0,0]]))},torch.tensor([0,2]))
        box = torch.ones(4,1)
        batch = SubproblemBatch.from_bounds(Bounds(-box,box))
        batch.spec_rows = torch.tensor([[0],[2],[2],[0]])
        batch.split_signs={fixture.lid:torch.tensor([[[1.,0]],[[1.,0]],[[-1.,0]],[[1.,0]]])}
        parents = torch.tensor([8,3,2,1])
        out,kept=bank.before_push(batch,parents)
        self.assertEqual(sorted(kept.tolist()),[1,2,8])
        self.assertEqual(out.batch_size,3)
        self.assertEqual(bank.metadata()['row_climb_saved_bounds'],1)
        self.assertEqual(bank.metadata()['row_climb_imported'],1)

    def test_projection_all_reordered_prefixes(self):
        from itertools import permutations
        from act.back_end.bab.climb_residual import OpenProjection
        columns = torch.tensor([3,7,1,9])
        alive = torch.tensor([[1,0,0,1],[0,1,0,1],[1,1,1,1],[1,1,1,1]],dtype=torch.bool)
        query = OpenProjection(columns, alive, .002)
        for order in permutations((9,7,14,3)):
            plan = query.compile(torch.tensor(order))
            for signs in product((False,True),repeat=len(order)):
                prior = torch.zeros(1,dtype=torch.long)
                prefix = {}
                for depth,(col,sign) in enumerate(zip(order,signs),1):
                    prefix[col] = sign
                    if depth not in plan:
                        continue
                    prior,ok=query.match(torch.tensor([signs[:depth]]),prior,plan[depth])
                    ref=any(all(c not in prefix or prefix[c]==v for c,v in zip(columns.tolist(),row))
                            for row in alive.tolist())
                    self.assertEqual(bool(ok),ref)

    def test_projection_row_scope_and_propagation(self):
        from act.back_end.bab.climb_residual import OpenProjection
        fixture = test_row_climb.TestRowLibrary()
        fixture.setUp()
        query = OpenProjection(torch.tensor([2,1]),torch.tensor([[True,False],[False,True]]),.02)
        bank=fixture.bank
        bank.import_residual({2: SimpleNamespace(bank=None,partition=query)},torch.tensor([0,2]))
        box = torch.ones(4,1)
        batch = SubproblemBatch.from_bounds(Bounds(-box,box))
        batch.spec_rows = torch.tensor([[0],[2],[2],[2]])
        batch.split_signs={fixture.lid:torch.tensor([[[1.,1.]],[[1.,0.]],[[-1.,0.]],[[1.,1.]]])}
        reduced,idx=bank.before_push(batch,torch.arange(4))
        self.assertEqual(idx.tolist(),[0,1,2])
        self.assertEqual(reduced.split_signs[fixture.lid][:,0].tolist(),[[1,1],[1,-1],[-1,1]])
        self.assertEqual(bank.forced,2)

    def test_imported_clause_index_padding_and_absent_columns(self):
        from act.back_end.bab.climb_residual import index_proofs,covered
        bank=torch.tensor([[2,-1,0],[3,2,-1],[1,0,0],[7,0,0]])
        schedule=index_proofs(bank,torch.tensor([3,2,1]))
        self.assertEqual(set(schedule),{3})
        signs=torch.tensor(list(product((False,True),repeat=3)))
        self.assertTrue(torch.equal(covered(signs,schedule[3]),signs[:,1]|signs[:,2]))
