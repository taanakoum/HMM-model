"""IT-004: LoRA wear sensor mechanics on a tiny stand-in backbone (no checkpoint download needed)."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from wp09 import wear_sensor as WS


class Attn(nn.Module):
    def __init__(self, d, names):
        super().__init__()
        for n in names:
            setattr(self, n, nn.Linear(d, d))
        self.names = names

    def forward(self, x):
        q = getattr(self, self.names[0])(x)
        v = getattr(self, self.names[-1])(x)
        return x + torch.tanh(q) * v


class Block(nn.Module):
    def __init__(self, d, nested, names):
        super().__init__()
        self.attention = nn.Module()
        if nested:  # older transformers: layer.attention.attention.query/value
            self.attention.attention = Attn(d, names)
            self.run = self.attention.attention
        else:  # newer transformers: layer.attention.q_proj/v_proj
            self.attention = Attn(d, names)
            self.run = self.attention

    def forward(self, x):
        return self.run(x)


class TinyViT(nn.Module):
    def __init__(self, d=8, nested=False):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)
        names = ("query", "key", "value") if nested else ("q_proj", "k_proj", "v_proj")
        self.embed = nn.Linear(3, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([Block(d, nested, names) for _ in range(2)])

    def forward(self, pixel_values):
        t = self.embed(pixel_values.flatten(2).transpose(1, 2))
        h = torch.cat((self.cls.expand(len(t), -1, -1), t), 1)
        for blk in self.encoder.layer:
            h = blk(h)
        return SimpleNamespace(last_hidden_state=h)


class LoRA(unittest.TestCase):
    def test_wrapped_layer_is_exact_at_init_and_only_adapters_train(self):
        torch.manual_seed(0)
        base = nn.Linear(6, 5)
        x = torch.randn(4, 6)
        ref = base(x).detach()
        lo = WS.LoRALinear(base, rank=2, alpha=4.0)
        torch.testing.assert_close(lo(x), ref)  # B = 0 at init
        lo(x).sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertIsNotNone(lo.B.grad)

    def test_injection_finds_query_value_in_both_layouts(self):
        for nested in (False, True):
            m = TinyViT(nested=nested)
            hits = WS.add_lora(m, 2, 4.0)
            self.assertEqual(len(hits), 4)  # 2 layers x (query, value); keys untouched
            self.assertTrue(all(h.endswith(("q_proj", "v_proj", "query", "value")) for h in hits))
            trainable = [n for n, p in m.named_parameters() if p.requires_grad]
            self.assertTrue(trainable and all(n.endswith((".A", ".B")) for n in trainable))

    def test_injection_fails_loudly_without_targets(self):
        with self.assertRaises(RuntimeError):
            WS.add_lora(nn.Sequential(nn.Linear(3, 3)), 2, 4.0)

    def test_sensor_trains_and_keeps_only_adapters_and_head(self):
        torch.manual_seed(0)
        x = torch.randn(48, 3, 4, 4)
        y = (x.mean((1, 2, 3)) * 0.5 + 1.0).float()  # a learnable 'wear' signal
        w = torch.ones(48)
        model, best_epoch, best, curve = WS.train_sensor(x, y, w, x[:8], y[:8], torch.device("cpu"), max_epochs=15,
                                                         log=lambda s: None, backbone=TinyViT())
        self.assertLess(curve[-1]["train"], curve[0]["train"])
        self.assertTrue(1 <= best_epoch <= 15)
        keys = model.trainable_state().keys()
        self.assertTrue(keys and all(k.endswith((".A", ".B")) or k.startswith("head.") for k in keys))

    def test_training_targets_come_from_the_given_tools_only(self):
        pics = {"T1": [("T1R1/end", None, None), ("T1R2/end", None, None)], "T9": [("T9R1/end", None, None)]}
        readings = {"T1": {"T1R1/end": 30.0, "T1R2/end": 40.0}, "T9": {"T9R1/end": 999.0}}
        items, tools = WS.labelled(["T1"], pics, readings)
        self.assertEqual(tools, ["T1", "T1"])
        self.assertEqual([it[0] for it in items], ["T1R1/end", "T1R2/end"])

    def test_increment_partners_come_from_the_same_tool(self):
        groups = torch.tensor([0, 0, 0, 1, 1, 2])
        gen = torch.Generator().manual_seed(0)
        idx = torch.arange(6)
        for _ in range(20):
            j = WS.partners(groups, idx, gen)
            self.assertTrue(torch.equal(groups[j], groups))  # same tool
            self.assertTrue(all(int(a) != int(b) for a, b in zip(j[:5], idx[:5])))  # another photo when there is one
            self.assertEqual(int(j[5]), 5)  # a tool with one photo pairs with itself (zero increment)

    def test_increment_term_enters_the_sensor_loss(self):
        torch.manual_seed(0)
        x = torch.randn(16, 3, 4, 4)
        groups = torch.tensor([0] * 8 + [1] * 8)
        y = (groups.float() * 0.8 + x.mean((1, 2, 3)) * 0.5 + 1.0).float()
        w = torch.ones(16)
        old = WS.CFG["increment"]
        try:
            losses = {}
            for inc in (0.0, 1.0):
                WS.CFG["increment"] = inc
                torch.manual_seed(1)  # identical backbone weights in both runs
                backbone = TinyViT()
                _, _, _, curve = WS.train_sensor(x, y, w, None, None, torch.device("cpu"), max_epochs=1,
                                                 log=lambda s: None, backbone=backbone, groups=groups)
                losses[inc] = curve[0]["train"]
        finally:
            WS.CFG["increment"] = old
        self.assertGreater(losses[1.0], losses[0.0])  # one batch: same level term plus a positive increment term
        self.assertGreater(WS.CFG["increment"], 0)  # the registered sensor trains on increments (IT-004)


if __name__ == "__main__":
    unittest.main()
