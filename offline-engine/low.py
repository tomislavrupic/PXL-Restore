"""Low-memory adapter from the V09 experiment.

DeFormer by Meta / facebookresearch. See DEFORMER-LICENSE.txt (CC BY-NC 4.0).
Modified inference splits independent tensor rows and runs decoder slots serially.
The attention groups, model weights and joint instrument context stay intact.
Only valid in inference mode with batch size 1 and the published DeFormer-M.
"""


def serial(self, x, levels, rows_per_item, summed_readout=False):
    import torch
    from deformer.model.blocks import PerSlotReadout

    assert not summed_readout and len(x) == rows_per_item
    out = []
    for k, item in enumerate(x.split(1)):
        for fusion, up, (skip, sizes, sizes_in) in zip(
            self.fusions, self.upsamplers, reversed(levels)
        ):
            item = fusion(item, skip)
            readout = up.slots[k] if isinstance(up, PerSlotReadout) else up
            item = readout(item, sizes, sizes_in)
        out.append(item)
    return torch.cat(out, 0)


def stream(self, x):
    import time

    batch, channels, frequencies, frames = x.shape
    slots, width = self.n_slots, self.width
    assert batch == 1 and channels == width
    a = x.new_empty((slots, frequencies, frames, width))
    for j in range(0, frequencies, 6):
        z = x[0, :, j:j+6].permute(1, 2, 0)
        expanded = self.expand(z).view(-1, frames, slots, width)
        a[:, j:j+6].copy_(expanded.permute(2, 0, 1, 3) + self.embed)
    for i, block in enumerate(self.blocks):
        print(time.strftime("%H:%M:%S"), "joint block", i + 1, flush=True)
        for j in range(0, frequencies, 3):
            u = a[:, j:j+3].permute(1, 0, 2, 3)
            u.copy_(block.time_attn(u.reshape(-1, slots * frames, channels)).view_as(u))
        for j in range(0, frames, 3):
            u = a[:, :, j:j+3].permute(2, 0, 1, 3)
            attn = block.freq_attn(u.reshape(-1, slots * frequencies, channels))
            u.copy_(block.mlp(attn).view_as(u))
    for j in range(slots):
        a[j].copy_(self.contract(a[j]) * self.affine_scale[j] + self.affine_shift[j])
    return a[None]


def limit(model):
    import torch

    model.bottleneck.forward = stream.__get__(model.bottleneck)
    for f in model.fusions:
        def tiled(x, skip, f=f):
            pairs = zip(x.split(24, dim=2), skip.split(24, dim=2))
            return torch.cat([f._fuse(i, j) for i, j in pairs], dim=2)
        f.forward = tiled
