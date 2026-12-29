"""Reconstruction from photon counts with one or more trained models, averaged over the 8 exact flips and rotations."""
import torch

import model
import physics


def fbp_hann(counts):
    """The organizers' baseline: Hann window, frequency scaling 0.641."""
    return physics.fbp(physics.post_log(counts), "hann", 0.641)


class Predictor:
    def __init__(self, weights, tta=True):
        """weights: files of train.py, or ['fbp'] for the baseline."""
        self.nets = [fbp_hann] if list(weights) == ["fbp"] else [model.load(w) for w in weights]
        self.turns = range(8) if tta and self.nets != [fbp_hann] else range(1)

    @torch.no_grad()
    def __call__(self, counts):
        total = 0
        for net in self.nets:
            for k in self.turns:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = net(physics.transform_sino(counts, k).contiguous())
                total = total + physics.untransform(x.float(), k)
        return (total / (len(self.nets) * len(self.turns))).clamp(0, 1)
