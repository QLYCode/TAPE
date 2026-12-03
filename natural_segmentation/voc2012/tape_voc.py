import argparse
from contextlib import nullcontext
from copy import deepcopy
import logging
import os
import pprint

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

from dataset.semi import SemiDataset
from model.semseg.dpt import DPT
from supervised import evaluate
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import count_params, init_log, AverageMeter
from util.dist_helper import setup_distributed
from tether_core import TetherAnchors, TetherPrototypes


parser = argparse.ArgumentParser(description='UniMatch V2: Pushing the Limit of Semi-Supervised Semantic Segmentation')
parser.add_argument('--config', type=str, required=True)
parser.add_argument('--labeled-id-path', type=str, required=True)
parser.add_argument('--unlabeled-id-path', type=str, required=True)
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--local_rank', '--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)
parser.add_argument('--anchor-file', type=str, required=True)
parser.add_argument('--reference', choices=['text', 'random', 'permuted', 'visual'], default='text')
parser.add_argument('--alpha-max', type=float, default=0.10)
parser.add_argument('--teacher-momentum', type=float, default=0.99)
parser.add_argument('--tape-temperature', type=float, default=0.10)
parser.add_argument('--tape-eta', type=float, default=0.10)
parser.add_argument('--tape-start-epoch', type=int, default=1)
parser.add_argument('--seed', type=int, default=1337)
parser.add_argument('--epochs', type=int, default=None)
parser.add_argument('--max-iters-per-epoch', type=int, default=0)
parser.add_argument('--skip-eval', action='store_true')
parser.add_argument('--accum-steps', type=int, default=1,
                    help='gradient accumulation: effective batch = batch_size x ngpus x accum_steps')
# component switches for the VOC ablation (defaults = full TAPE, unchanged behaviour)
parser.add_argument('--no-text-init', action='store_true',
                    help='TI off: do not initialise the visual prototypes V from the textual anchors')
parser.add_argument('--no-grad-isolation', action='store_true',
                    help='GI off: unlabeled (strong-view) branches may back-propagate into the anchors')


def broadcast_module(module):
    """Make every rank start from rank 0's anchors / prototypes (their init is not seeded per rank)."""
    for t in list(module.parameters()) + list(module.buffers()):
        dist.broadcast(t.data, src=0)


def allreduce_grads_mean(module, world_size):
    """anchors are outside DDP, so their gradients must be averaged across ranks by hand."""
    for p in module.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)


@torch.no_grad()
def update_prototypes_synced(prototypes, feat, labels, world_size):
    """Same EMA as TetherPrototypes.update, but class sums / counts are pooled over all ranks first,
    so every rank applies an identical update. Falls back to the original update on one GPU."""
    if world_size == 1:
        prototypes.update(feat, labels)
        return
    f = feat.float().permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
    y = labels.reshape(-1)
    keep = y >= 0
    f, y = f[keep], y[keep]
    onehot = F.one_hot(y, prototypes.k).float() if y.numel() else f.new_zeros(0, prototypes.k)
    stats = torch.cat([onehot.t() @ f, onehot.sum(0, keepdim=True).t()], dim=1)  # [K, C+1]
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    cnt = stats[:, -1]
    cen = stats[:, :-1] / cnt.clamp(min=1.0).unsqueeze(1)
    present = cnt > 0
    first = present & (prototypes.seen == 0)
    upd = present & ~first
    prototypes.V[first] = cen[first]
    prototypes.V[upd] = prototypes.momentum * prototypes.V[upd] + (1.0 - prototypes.momentum) * cen[upd]
    prototypes.seen[present] = 1.0


def forward_backward(model, prototypes, anchors, args, cfg, criterion_l, criterion_u, tape_active,
                     img_x, mask_x, img_u_s1, img_u_s2, mask_u_w, conf_u_w, ignore_mask,
                     cutmix_box1, cutmix_box2, accum):
    """Original UniMatch-V2 + TAPE forward and losses; backward on loss / accum (gradient accumulation)."""
    pred_x, feat_x = model(img_x, return_feature=True)
    pred_u_s, feat_u_s = model(torch.cat((img_u_s1, img_u_s2)), comp_drop=True, return_feature=True)
    pred_u_s1, pred_u_s2 = pred_u_s.chunk(2)
    feat_u_s1, feat_u_s2 = feat_u_s.chunk(2)
    tape_loss = pred_x.new_zeros(())
    if tape_active:
        proto_l = prototypes.make(anchors.proto(sg=False))
        proto_u = prototypes.make(anchors.proto(sg=not args.no_grad_isolation))   # GI: stop-grad on unlabeled paths
        z_x = prototypes.logits(feat_x, proto_l)
        z_s1 = prototypes.logits(feat_u_s1, proto_u)
        z_s2 = prototypes.logits(feat_u_s2, proto_u)
        pred_x = pred_x + args.alpha_max * F.interpolate(z_x, size=pred_x.shape[-2:], mode='bilinear', align_corners=False)
        pred_u_s1 = pred_u_s1 + args.alpha_max * F.interpolate(z_s1, size=pred_u_s1.shape[-2:], mode='bilinear', align_corners=False)
        pred_u_s2 = pred_u_s2 + args.alpha_max * F.interpolate(z_s2, size=pred_u_s2.shape[-2:], mode='bilinear', align_corners=False)
        y_proto = F.interpolate(mask_x.unsqueeze(1).float(), size=z_x.shape[-2:], mode='nearest').squeeze(1).long()
        tape_loss = args.tape_eta * F.cross_entropy(z_x.float(), y_proto, ignore_index=255)

    mask_u_w_cutmixed1, conf_u_w_cutmixed1, ignore_mask_cutmixed1 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
    mask_u_w_cutmixed2, conf_u_w_cutmixed2, ignore_mask_cutmixed2 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()

    mask_u_w_cutmixed1[cutmix_box1 == 1] = mask_u_w.flip(0)[cutmix_box1 == 1]
    conf_u_w_cutmixed1[cutmix_box1 == 1] = conf_u_w.flip(0)[cutmix_box1 == 1]
    ignore_mask_cutmixed1[cutmix_box1 == 1] = ignore_mask.flip(0)[cutmix_box1 == 1]

    mask_u_w_cutmixed2[cutmix_box2 == 1] = mask_u_w.flip(0)[cutmix_box2 == 1]
    conf_u_w_cutmixed2[cutmix_box2 == 1] = conf_u_w.flip(0)[cutmix_box2 == 1]
    ignore_mask_cutmixed2[cutmix_box2 == 1] = ignore_mask.flip(0)[cutmix_box2 == 1]

    loss_x = criterion_l(pred_x, mask_x)

    loss_u_s1 = criterion_u(pred_u_s1, mask_u_w_cutmixed1)
    loss_u_s1 = loss_u_s1 * ((conf_u_w_cutmixed1 >= cfg['conf_thresh']) & (ignore_mask_cutmixed1 != 255))
    loss_u_s1 = loss_u_s1.sum() / (ignore_mask_cutmixed1 != 255).sum().item()

    loss_u_s2 = criterion_u(pred_u_s2, mask_u_w_cutmixed2)
    loss_u_s2 = loss_u_s2 * ((conf_u_w_cutmixed2 >= cfg['conf_thresh']) & (ignore_mask_cutmixed2 != 255))
    loss_u_s2 = loss_u_s2.sum() / (ignore_mask_cutmixed2 != 255).sum().item()

    loss_u_s = (loss_u_s1 + loss_u_s2) / 2.0

    loss = (loss_x + loss_u_s) / 2.0 + tape_loss
    (loss / accum).backward()
    return loss.detach(), loss_x.detach(), loss_u_s.detach(), feat_x


class TapeEval(nn.Module):
    def __init__(self, net, anchors, prototypes, alpha):
        super().__init__()
        self.net = net
        self._anchors = [anchors]
        self._prototypes = [prototypes]
        self.alpha = float(alpha)

    def forward(self, x):
        logits, feat = self.net(x, return_feature=True)
        proto = self._prototypes[0].make(self._anchors[0].proto(sg=True))
        z = self._prototypes[0].logits(feat, proto)
        return logits + self.alpha * F.interpolate(
            z, size=logits.shape[-2:], mode='bilinear', align_corners=False)


def main():
    args = parser.parse_args()

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    if args.epochs is not None:
        cfg['epochs'] = args.epochs

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        
        writer = SummaryWriter(args.save_path)
        
        os.makedirs(args.save_path, exist_ok=True)

    cudnn.enabled = True
    cudnn.benchmark = True

    model_configs = {
        'small': {'encoder_size': 'small', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'base': {'encoder_size': 'base', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'large': {'encoder_size': 'large', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'giant': {'encoder_size': 'giant', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    model = DPT(**{**model_configs[cfg['backbone'].split('_')[-1]], 'nclass': cfg['nclass']})
    state_dict = torch.load(f'./pretrained/{cfg["backbone"]}.pth')
    model.backbone.load_state_dict(state_dict)

    anchor_obj = torch.load(args.anchor_file, map_location='cpu')
    if isinstance(anchor_obj, dict):
        anchor_base = anchor_obj.get('embeddings', anchor_obj.get('anchors'))
    else:
        anchor_base = anchor_obj
    if anchor_base is None or anchor_base.ndim != 2 or anchor_base.shape[0] != cfg['nclass']:
        raise ValueError('anchor file must contain a [nclass, dim] embeddings tensor')
    source = 'random' if args.reference == 'random' else 'text'
    permute = args.reference == 'permuted'
    alpha = 0.0 if args.reference == 'visual' else args.alpha_max
    deep_dim = model.backbone.embed_dim
    anchors = TetherAnchors(anchor_base, sem_dim=deep_dim, proto_dim=deep_dim,
                            source=source, permute=permute, seed=args.seed)
    prototypes = TetherPrototypes(cfg['nclass'], deep_dim, beta=alpha, beta_mode='const',
                                  momentum=args.teacher_momentum,
                                  temperature=args.tape_temperature,
                                  init_mode='centroid' if args.reference == 'visual' else 'text')
    if args.reference != 'visual' and not args.no_text_init:
        prototypes.init_from_text(anchors.proto(sg=False).detach())
        
    if cfg['lock_backbone']:
        model.lock_backbone()
    
    optimizer = AdamW(
        [
            {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': cfg['lr']},
            {'params': [param for name, param in model.named_parameters() if 'backbone' not in name], 'lr': cfg['lr'] * cfg['lr_multi']},
            {'params': anchors.parameters(), 'lr': cfg['lr'] * cfg['lr_multi']}
        ], 
        lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.01
    )
    
    if rank == 0:
        logger.info('Total params: {:.1f}M'.format(count_params(model)))
        logger.info('Encoder params: {:.1f}M'.format(count_params(model.backbone)))
        logger.info('Decoder params: {:.1f}M\n'.format(count_params(model.head)))
    
    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()
    anchors.cuda()
    prototypes.cuda()
    if world_size > 1:
        broadcast_module(anchors)
        broadcast_module(prototypes)
    accum = max(1, args.accum_steps)

    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False, output_device=local_rank, find_unused_parameters=True
    )
    
    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False
    
    if cfg['criterion']['name'] == 'CELoss':
        criterion_l = nn.CrossEntropyLoss(**cfg['criterion']['kwargs']).cuda(local_rank)
    elif cfg['criterion']['name'] == 'OHEM':
        criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    else:
        raise NotImplementedError('%s criterion is not implemented' % cfg['criterion']['name'])

    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda(local_rank)

    trainset_u = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_u', cfg['crop_size'], args.unlabeled_id_path
    )
    trainset_l = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'train_l', cfg['crop_size'], args.labeled_id_path, nsample=len(trainset_u.ids)
    )
    valset = SemiDataset(
        cfg['dataset'], cfg['data_root'], 'val'
    )
    
    trainsampler_l = torch.utils.data.distributed.DistributedSampler(trainset_l)
    trainloader_l = DataLoader(
        trainset_l, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True, sampler=trainsampler_l
    )
    
    trainsampler_u = torch.utils.data.distributed.DistributedSampler(trainset_u)
    trainloader_u = DataLoader(
        trainset_u, batch_size=cfg['batch_size'], pin_memory=True, num_workers=4, drop_last=True, sampler=trainsampler_u
    )
    
    valsampler = torch.utils.data.distributed.DistributedSampler(valset)
    valloader = DataLoader(
        valset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=valsampler
    )
    
    steps_per_epoch = len(trainloader_u) // accum          # optimizer steps per epoch
    total_iters = steps_per_epoch * cfg['epochs']           # total optimizer steps (lr / EMA schedule)
    previous_best, previous_best_ema = 0.0, 0.0
    best_epoch, best_epoch_ema = 0, 0
    epoch = -1
    
    if os.path.exists(os.path.join(args.save_path, 'latest.pth')):
        checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'), map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        model_ema.load_state_dict(checkpoint['model_ema'])
        anchors.load_state_dict(checkpoint['anchors'])
        prototypes.load_state_dict(checkpoint['prototypes'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint['previous_best']
        previous_best_ema = checkpoint['previous_best_ema']
        best_epoch = checkpoint['best_epoch']
        best_epoch_ema = checkpoint['best_epoch_ema']
        
        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)
    
    for epoch in range(epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info('===========> Epoch: {:}, Previous best: {:.2f} @epoch-{:}, '
                        'EMA: {:.2f} @epoch-{:}'.format(epoch, previous_best, best_epoch, previous_best_ema, best_epoch_ema))
        
        total_loss  = AverageMeter()
        total_loss_x = AverageMeter()
        total_loss_s = AverageMeter()
        total_mask_ratio = AverageMeter()

        trainloader_l.sampler.set_epoch(epoch)
        trainloader_u.sampler.set_epoch(epoch)

        loader = zip(trainloader_l, trainloader_u)
        
        model.train()

        for i, ((img_x, mask_x),
                (img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2)) in enumerate(loader):
            if args.max_iters_per_epoch > 0 and i >= args.max_iters_per_epoch:
                break
            if i >= steps_per_epoch * accum:   # drop an incomplete accumulation window at epoch end
                break
            is_step = (i + 1) % accum == 0
            if i % accum == 0:
                optimizer.zero_grad()

            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_u_w, img_u_s1, img_u_s2 = img_u_w.cuda(), img_u_s1.cuda(), img_u_s2.cuda()
            ignore_mask, cutmix_box1, cutmix_box2 = ignore_mask.cuda(), cutmix_box1.cuda(), cutmix_box2.cuda()
            
            tape_active = epoch >= args.tape_start_epoch
            with torch.no_grad():
                pred_u_w, feat_u_w = model_ema(img_u_w, return_feature=True)
                if tape_active:
                    proto_t = prototypes.make(anchors.proto(sg=True))
                    z_u_w = prototypes.logits(feat_u_w, proto_t)
                    pred_u_w = pred_u_w + args.alpha_max * F.interpolate(
                        z_u_w, size=pred_u_w.shape[-2:], mode='bilinear', align_corners=False)
                pred_u_w = pred_u_w.detach()
                conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
                mask_u_w = pred_u_w.argmax(dim=1)
            
            img_u_s1[cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1] = img_u_s1.flip(0)[cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1]
            img_u_s2[cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1] = img_u_s2.flip(0)[cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1]
            
            sync_ctx = nullcontext() if (is_step or world_size == 1) else model.no_sync()
            with sync_ctx:
                loss, loss_x, loss_u_s, feat_x = forward_backward(
                    model, prototypes, anchors, args, cfg, criterion_l, criterion_u, tape_active,
                    img_x, mask_x, img_u_s1, img_u_s2, mask_u_w, conf_u_w, ignore_mask,
                    cutmix_box1, cutmix_box2, accum)

            if is_step:
                if world_size > 1:
                    allreduce_grads_mean(anchors, world_size)
                optimizer.step()

            with torch.no_grad():
                y_proto = F.interpolate(mask_x.unsqueeze(1).float(), size=feat_x.shape[-2:], mode='nearest').squeeze(1).long()
                y_proto[y_proto == 255] = -1
                update_prototypes_synced(prototypes, feat_x.detach(), y_proto, world_size)

            total_loss.update(loss.item())
            total_loss_x.update(loss_x.item())
            total_loss_s.update(loss_u_s.item())
            mask_ratio = ((conf_u_w >= cfg['conf_thresh']) & (ignore_mask != 255)).sum().item() / (ignore_mask != 255).sum()
            total_mask_ratio.update(mask_ratio.item())

            iters = epoch * steps_per_epoch + i // accum   # optimizer-step index
            if is_step:
                lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
                optimizer.param_groups[0]["lr"] = lr
                optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']
                optimizer.param_groups[2]["lr"] = lr * cfg['lr_multi']

                ema_ratio = min(1 - 1 / (iters + 1), args.teacher_momentum)

                for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                    param_ema.copy_(param_ema * ema_ratio + param.detach() * (1 - ema_ratio))
                for buffer, buffer_ema in zip(model.buffers(), model_ema.buffers()):
                    buffer_ema.copy_(buffer_ema * ema_ratio + buffer.detach() * (1 - ema_ratio))

            if rank == 0:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss_x.item(), iters)
                writer.add_scalar('train/loss_s', loss_u_s.item(), iters)
                writer.add_scalar('train/mask_ratio', mask_ratio, iters)

            if (i % max(1, len(trainloader_u) // 8) == 0) and (rank == 0):
                logger.info('Iters: {:}, LR: {:.7f}, Total loss: {:.3f}, Loss x: {:.3f}, Loss s: {:.3f}, Mask ratio: '
                            '{:.3f}'.format(i, optimizer.param_groups[0]['lr'], total_loss.avg, total_loss_x.avg,
                                            total_loss_s.avg, total_mask_ratio.avg))
        
        if args.skip_eval:
            continue
        eval_mode = 'sliding_window' if cfg['dataset'] == 'cityscapes' else 'original'
        eval_model = TapeEval(model, anchors, prototypes, args.alpha_max) if tape_active else model
        eval_model_ema = TapeEval(model_ema, anchors, prototypes, args.alpha_max) if tape_active else model_ema
        mIoU, iou_class = evaluate(eval_model, valloader, eval_mode, cfg, multiplier=14)
        mIoU_ema, iou_class_ema = evaluate(eval_model_ema, valloader, eval_mode, cfg, multiplier=14)
        
        if rank == 0:
            for (cls_idx, iou) in enumerate(iou_class):
                logger.info('***** Evaluation ***** >>>> Class [{:} {:}] IoU: {:.2f}, '
                            'EMA: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou, iou_class_ema[cls_idx]))
            logger.info('***** Evaluation {} ***** >>>> MeanIoU: {:.2f}, EMA: {:.2f}\n'.format(eval_mode, mIoU, mIoU_ema))
            
            writer.add_scalar('eval/mIoU', mIoU, epoch)
            writer.add_scalar('eval/mIoU_ema', mIoU_ema, epoch)
            for i, iou in enumerate(iou_class):
                writer.add_scalar('eval/%s_IoU' % (CLASSES[cfg['dataset']][i]), iou, epoch)
                writer.add_scalar('eval/%s_IoU_ema' % (CLASSES[cfg['dataset']][i]), iou_class_ema[i], epoch)

        is_best = mIoU >= previous_best
        
        previous_best = max(mIoU, previous_best)
        previous_best_ema = max(mIoU_ema, previous_best_ema)
        if mIoU == previous_best:
            best_epoch = epoch
        if mIoU_ema == previous_best_ema:
            best_epoch_ema = epoch
        
        if rank == 0:
            checkpoint = {
                'model': model.state_dict(),
                'model_ema': model_ema.state_dict(),
                'anchors': anchors.state_dict(),
                'prototypes': prototypes.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'previous_best': previous_best,
                'previous_best_ema': previous_best_ema,
                'best_epoch': best_epoch,
                'best_epoch_ema': best_epoch_ema
            }
            torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth'))
            if is_best:
                torch.save(checkpoint, os.path.join(args.save_path, 'best.pth'))


if __name__ == '__main__':
    main()
