"""CPU tests (fc_test_v3 P4): router scoring "sqrtsoftplus" (DeepSeek-V4) is sqrt(softplus(logit)) in the
reference router (ref_stage_lib.topk_route) and in the harness's tie-gap scores (layer_compare.choice_scores),
not a silent sigmoid; an unknown scoring name is an error."""

import os
import sys
import unittest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    import layer_compare as LCMP
    import ref_stage_lib as L


def _sqrtsoftplus_route(logits, bias, k, scale):
    s = torch.nn.functional.softplus(logits.double()).sqrt()
    ids = (s + bias.double()).topk(k, dim=-1).indices
    w = s.gather(1, ids)
    return w / w.sum(-1, keepdim=True) * scale, ids


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class RouterScoringTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.logits = torch.randn(5, 16, generator=g)
        # a bias that changes the choice between sigmoid and sqrtsoftplus scores
        self.bias = torch.linspace(-0.6, 0.6, 16)

    def test_topk_route_sqrtsoftplus_weights_and_ids(self):
        w, ids = L.topk_route(self.logits, 4, scoring="sqrtsoftplus", bias=self.bias, renormalize=True,
                              routed_scale=1.5, renorm_eps=0.0)
        rw, rids = _sqrtsoftplus_route(self.logits, self.bias, 4, 1.5)
        self.assertTrue(torch.equal(ids, rids))
        self.assertTrue(torch.allclose(w, rw, atol=1e-12))

    def test_choice_scores_sqrtsoftplus(self):
        s = LCMP.choice_scores(self.logits, scoring="sqrtsoftplus", bias=self.bias)
        ref = torch.nn.functional.softplus(self.logits.double()).sqrt() + self.bias.double()
        self.assertTrue(torch.allclose(s, ref))

    def test_unknown_scoring_is_an_error(self):
        with self.assertRaises(ValueError):
            L.topk_route(self.logits, 2, scoring="sqrt_softplus")
        with self.assertRaises(ValueError):
            LCMP.choice_scores(self.logits, scoring="tanh")

    def test_softmax_and_sigmoid_unchanged(self):
        x = self.logits.double()
        self.assertTrue(torch.allclose(LCMP.choice_scores(self.logits, scoring="softmax"), x.softmax(-1)))
        self.assertTrue(torch.allclose(LCMP.choice_scores(self.logits, scoring="sigmoid"), x.sigmoid()))
        w, ids = L.topk_route(self.logits, 2, scoring="softmax", renorm_eps=0.0)
        ref = x.softmax(-1).topk(2, dim=-1)
        self.assertTrue(torch.equal(ids, ref.indices))


if __name__ == "__main__":
    unittest.main()
