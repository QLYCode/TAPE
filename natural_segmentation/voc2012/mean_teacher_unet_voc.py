"""Single-GPU Mean Teacher baseline with a UNet backbone on Pascal VOC."""
import argparse
import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from dataset.semi import SemiDataset


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True))
    def forward(self, x): return self.net(x)


class UNet(nn.Module):
    def __init__(self, nclass=21):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = Block(3, 64), Block(64, 128), Block(128, 256), Block(256, 512)
        self.b = Block(512, 1024)
        self.d4, self.d3, self.d2, self.d1 = Block(1024 + 512, 512), Block(512 + 256, 256), Block(256 + 128, 128), Block(128 + 64, 64)
        self.out = nn.Conv2d(64, nclass, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        b = self.b(F.max_pool2d(e4, 2))
        d4 = self.d4(torch.cat([F.interpolate(b, e4.shape[-2:], mode='bilinear', align_corners=False), e4], 1))
        d3 = self.d3(torch.cat([F.interpolate(d4, e3.shape[-2:], mode='bilinear', align_corners=False), e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, e2.shape[-2:], mode='bilinear', align_corners=False), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, e1.shape[-2:], mode='bilinear', align_corners=False), e1], 1))
        return self.out(d1)


@torch.no_grad()
def evaluate(model, loader, nclass):
    model.eval(); hist = torch.zeros(nclass, nclass, device='cuda', dtype=torch.float64)
    for img, mask, _ in loader:
        pred = model(img.cuda()).argmax(1); target = mask.cuda(); keep = target != 255
        idx = target[keep] * nclass + pred[keep]
        hist += torch.bincount(idx, minlength=nclass * nclass).reshape(nclass, nclass)
    iou = hist.diag() / (hist.sum(1) + hist.sum(0) - hist.diag()).clamp_min(1)
    model.train(); return 100.0 * iou.mean().item(), (100.0 * iou).cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True); p.add_argument('--labeled-id-path', required=True)
    p.add_argument('--unlabeled-id-path', required=True); p.add_argument('--save-path', required=True)
    p.add_argument('--momentum', type=float, default=0.99); p.add_argument('--seed', type=int, default=1337)
    a = p.parse_args(); cfg = yaml.safe_load(open(a.config)); os.makedirs(a.save_path, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    student = UNet(cfg['nclass']).cuda(); teacher = copy.deepcopy(student).eval()
    for q in teacher.parameters(): q.requires_grad = False
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
    ds_u = SemiDataset(cfg['dataset'], cfg['data_root'], 'train_u', cfg['crop_size'], a.unlabeled_id_path)
    ds_l = SemiDataset(cfg['dataset'], cfg['data_root'], 'train_l', cfg['crop_size'], a.labeled_id_path, nsample=len(ds_u))
    ds_v = SemiDataset(cfg['dataset'], cfg['data_root'], 'val')
    lu = DataLoader(ds_u, cfg['batch_size'], shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    ll = DataLoader(ds_l, cfg['batch_size'], shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    lv = DataLoader(ds_v, 1, num_workers=2, pin_memory=True)
    best = -1.0
    log = open(os.path.join(a.save_path, 'metrics.tsv'), 'a', buffering=1)
    for epoch in range(cfg['epochs']):
        student.train()
        for (x, y), (uw, us1, _, ign, _, _) in zip(ll, lu):
            x, y, uw, us1, ign = x.cuda(), y.cuda(), uw.cuda(), us1.cuda(), ign.cuda()
            with torch.no_grad():
                tw = teacher(uw); conf, pseudo = tw.softmax(1).max(1)
            lx = F.cross_entropy(student(x), y, ignore_index=255)
            ce = F.cross_entropy(student(us1), pseudo, reduction='none')
            valid = (conf >= cfg['conf_thresh']) & (ign != 255)
            luu = (ce * valid).sum() / valid.sum().clamp_min(1)
            loss = 0.5 * (lx + luu); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for ps, pt in zip(student.parameters(), teacher.parameters()): pt.mul_(a.momentum).add_(ps, alpha=1-a.momentum)
        sm, _ = evaluate(student, lv, cfg['nclass']); tm, cls = evaluate(teacher, lv, cfg['nclass'])
        log.write(f"{epoch+1}\t{sm:.4f}\t{tm:.4f}\t" + ','.join(f'{v:.4f}' for v in cls) + '\n')
        state = {'student': student.state_dict(), 'teacher': teacher.state_dict(), 'epoch': epoch+1, 'student_miou': sm, 'teacher_miou': tm}
        torch.save(state, os.path.join(a.save_path, 'latest.pth'))
        if tm >= best: best = tm; torch.save(state, os.path.join(a.save_path, 'best.pth'))
        print(f'epoch={epoch+1} student={sm:.2f} teacher={tm:.2f} best={best:.2f}', flush=True)


if __name__ == '__main__': main()
