# -*- coding: utf-8 -*-


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class WeightedSmoothL1Loss(nn.Module):
    """
    Code-wise Weighted Smooth L1 Loss modified based on fvcore.nn.smooth_l1_loss
    https://github.com/facebookresearch/fvcore/blob/master/fvcore/nn/smooth_l1_loss.py
                  | 0.5 * x ** 2 / beta   if abs(x) < beta
    smoothl1(x) = |
                  | abs(x) - 0.5 * beta   otherwise,
    where x = input - target.
    """

    def __init__(self, beta: float = 1.0 / 9.0, code_weights: list = None):
        """
        Args:
            beta: Scalar float.
                L1 to L2 change point.
                For beta values < 1e-5, L1 loss is computed.
            code_weights: (#codes) float list if not None.
                Code-wise weights.
        """
        super(WeightedSmoothL1Loss, self).__init__()
        self.beta = beta
        if code_weights is not None:
            self.code_weights = np.array(code_weights, dtype=np.float32)
            self.code_weights = torch.from_numpy(self.code_weights).cuda()

    @staticmethod
    def smooth_l1_loss(diff, beta):
        if beta < 1e-5:
            loss = torch.abs(diff)
        else:
            n = torch.abs(diff)
            loss = torch.where(n < beta, 0.5 * n ** 2 / beta, n - 0.5 * beta)

        return loss

    def forward(self, input: torch.Tensor,
                target: torch.Tensor, weights: torch.Tensor = None):
        """
        Args:
            input: (B, #anchors, #codes) float tensor.
                Ecoded predicted locations of objects.
            target: (B, #anchors, #codes) float tensor.
                Regression targets.
            weights: (B, #anchors) float tensor if not None.

        Returns:
            loss: (B, #anchors) float tensor.
                Weighted smooth l1 loss without reduction.
        """
        target = torch.where(torch.isnan(target), input, target)  # ignore nan targets

        diff = input - target
        loss = self.smooth_l1_loss(diff, self.beta)

        # anchor-wise weighting
        if weights is not None:
            assert weights.shape[0] == loss.shape[0] and weights.shape[1] == loss.shape[1]
            loss = loss * weights.unsqueeze(-1)

        return loss


class MineLoss(nn.Module):
    def __init__(self, args):
        super(MineLoss, self).__init__()
        self.reg_loss_func = WeightedSmoothL1Loss()
        self.alpha = 0.25
        self.gamma = 2.0

        self.cls_weight = args['cls_weight']
        self.reg_coe = args['reg']
        self.loss_dict = {}

    def forward(self, output_dict, target_dict, prefix=''):
        """
        Parameters
        ----------
        output_dict : dict
        target_dict : dict
        """
        rm = output_dict['rm{}'.format(prefix)]  # [B, 14, 50, 176]
        psm = output_dict['psm{}'.format(prefix)]  # [B, 2, 50, 176]
        targets = target_dict['targets']

        cls_preds = psm.permute(0, 2, 3, 1).contiguous()  # N, C, H, W -> N, H, W, C

        box_cls_labels = target_dict['pos_equal_one']  # [B, 50, 176, 2]
        box_cls_labels = box_cls_labels.view(psm.shape[0], -1).contiguous()

        positives = box_cls_labels > 0
        negatives = box_cls_labels == 0
        negative_cls_weights = negatives * 1.0
        cls_weights = (negative_cls_weights + 1.0 * positives).float()
        reg_weights = positives.float()

        pos_normalizer = positives.sum(1, keepdim=True).float()
        reg_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_targets = box_cls_labels
        cls_targets = cls_targets.unsqueeze(dim=-1)

        cls_targets = cls_targets.squeeze(dim=-1)
        one_hot_targets = torch.zeros(
            *list(cls_targets.shape), 2,
            dtype=cls_preds.dtype, device=cls_targets.device
        )
        one_hot_targets.scatter_(-1, cls_targets.unsqueeze(dim=-1).long(), 1.0)
        cls_preds = cls_preds.view(psm.shape[0], -1, 1)
        one_hot_targets = one_hot_targets[..., 1:]

        cls_loss_src = self.cls_loss_func(cls_preds,
                                          one_hot_targets,
                                          weights=cls_weights)  # [N, M]
        cls_loss = cls_loss_src.sum() / psm.shape[0]
        conf_loss = cls_loss * self.cls_weight

        # regression
        rm = rm.permute(0, 2, 3, 1).contiguous()
        rm = rm.view(rm.size(0), -1, 7)
        targets = targets.view(targets.size(0), -1, 7)
        box_preds_sin, reg_targets_sin = self.add_sin_difference(rm,
                                                                 targets)
        loc_loss_src = \
            self.reg_loss_func(box_preds_sin,
                               reg_targets_sin,
                               weights=reg_weights)
        reg_loss = loc_loss_src.sum() / rm.shape[0]
        reg_loss *= self.reg_coe

        total_loss = reg_loss + conf_loss

        self.loss_dict.update({'total_loss{}'.format(prefix): total_loss,
                               'reg_loss{}'.format(prefix): reg_loss,
                               'conf_loss{}'.format(prefix): conf_loss})

        return total_loss

    def cls_loss_func(self, input: torch.Tensor,
                      target: torch.Tensor,
                      weights: torch.Tensor):
        """
        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets
            weights: (B, #anchors) float tensor.
                Anchor-wise weights.

        Returns:
            weighted_loss: (B, #anchors, #classes) float tensor after weighting.
        """
        pred_sigmoid = torch.sigmoid(input)
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)
        pt = target * (1.0 - pred_sigmoid) + (1.0 - target) * pred_sigmoid
        focal_weight = alpha_weight * torch.pow(pt, self.gamma)

        bce_loss = self.sigmoid_cross_entropy_with_logits(input, target)

        loss = focal_weight * bce_loss

        if weights.shape.__len__() == 2 or \
                (weights.shape.__len__() == 1 and target.shape.__len__() == 2):
            weights = weights.unsqueeze(-1)

        assert weights.shape.__len__() == loss.shape.__len__()

        return loss * weights

    @staticmethod
    def sigmoid_cross_entropy_with_logits(input: torch.Tensor, target: torch.Tensor):
        """ PyTorch Implementation for tf.nn.sigmoid_cross_entropy_with_logits:
            max(x, 0) - x * z + log(1 + exp(-abs(x))) in
            https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid_cross_entropy_with_logits

        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets

        Returns:
            loss: (B, #anchors, #classes) float tensor.
                Sigmoid cross entropy loss without reduction
        """
        loss = torch.clamp(input, min=0) - input * target + \
               torch.log1p(torch.exp(-torch.abs(input)))
        return loss

    @staticmethod
    def add_sin_difference(boxes1, boxes2, dim=6):
        assert dim != -1
        rad_pred_encoding = torch.sin(boxes1[..., dim:dim + 1]) * \
                            torch.cos(boxes2[..., dim:dim + 1])
        rad_tg_encoding = torch.cos(boxes1[..., dim:dim + 1]) * \
                          torch.sin(boxes2[..., dim:dim + 1])

        boxes1 = torch.cat([boxes1[..., :dim], rad_pred_encoding,
                            boxes1[..., dim + 1:]], dim=-1)
        boxes2 = torch.cat([boxes2[..., :dim], rad_tg_encoding,
                            boxes2[..., dim + 1:]], dim=-1)
        return boxes1, boxes2

    #     def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
    #         """
    #         Print out  the loss function for current iteration.
    # s
    #         Parameters
    #         ----------
    #         epoch : int
    #             Current epoch for training.
    #         batch_id : int
    #             The current batch.
    #         batch_len : int
    #             Total batch length in one iteration of training,
    #         writer : SummaryWriter
    #             Used to visualize on tensorboard
    #         """
    #         total_loss = self.loss_dict['total_loss']
    #         reg_loss = self.loss_dict['reg_loss']
    #         conf_loss = self.loss_dict['conf_loss']
    #         if pbar is None:
    #             print("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
    #                 " || Loc Loss: %.4f" % (
    #                     epoch, batch_id + 1, batch_len,
    #                     total_loss.item(), conf_loss.item(), reg_loss.item()))
    #         else:
    #             pbar.set_description("[epoch %d][%d/%d], || Loss: %.4f || Conf Loss: %.4f"
    #                   " || Loc Loss: %.4f" % (
    #                       epoch, batch_id + 1, batch_len,
    #                       total_loss.item(), conf_loss.item(), reg_loss.item()))

    #         writer.add_scalar('Regression_loss', reg_loss.item(),
    #                           epoch*batch_len + batch_id)
    #         writer.add_scalar('Confidence_loss', conf_loss.item(),
    #                           epoch*batch_len + batch_id)

    def logging(self, epoch, batch_id, batch_len, writer=None, pbar=None, extra_losses=None):
        """
        Print out the loss function for current iteration.
        """
        total_loss = [v.item() for k, v in self.loss_dict.items() if 'total_loss' in k]
        total_loss = sum(total_loss) if total_loss else 0

        # 【修改】如果传入了额外的损失，也将其加入总损失中用于显示
        if extra_losses:
            total_loss += extra_losses['total_corr_loss'].item()

        print_msg = "[epoch {}][{}/{}],||Loss:{:.4f}||".format(epoch, batch_id + 1, batch_len, total_loss)
        
        # 打印检测损失
        for k, v in self.loss_dict.items():
            print_msg += '{}:{:.4f}|'.format(k.replace('_loss', ''), v.item())

        # 【新增】打印补偿损失
        if extra_losses:
            for k, v in extra_losses.items():
                # 为了简洁，我们缩写一下键名
                short_k = k.replace('total_corr_loss', 'corr_total').replace('corr_', 'c_')
                print_msg += '{}:{:.4f}|'.format(short_k, v.item())
        
        if pbar:
             pbar.set_description(print_msg)
        else:
             print(print_msg)

        if writer is not None:
            for k, v in self.loss_dict.items():
                writer.add_scalar('detection_loss/' + k, v.item(), epoch * batch_len + batch_id)


# ===================================================================
# 新增: 补偿模块 (Corrector) 的损失函数
# ===================================================================

def total_variation_loss(offset):
    """
    计算偏移场的总变分损失 (TV Loss)，以促进平滑。
    """
    # offset shape: [N, 2*k*k, H, W]
    # 我们只对 dx, dy 坐标进行平滑
    N, _, H, W = offset.shape
    # 将偏移量重塑以便于分别处理x和y方向的偏移
    offset = offset.view(N, -1, 2, H, W)  # [N, k*k, 2, H, W]

    # 计算水平方向的差异
    dx = torch.abs(offset[:, :, 0, :, :-1] - offset[:, :, 0, :, 1:])
    # 计算垂直方向的差异
    dy = torch.abs(offset[:, :, 0, :-1, :] - offset[:, :, 0, 1:, :])

    return (dx.mean() + dy.mean())


def offset_magnitude_loss(offset):
    """
    计算偏移场的L2范数，以惩罚过大的偏移量。
    """
    return offset.norm(p=2, dim=1).mean()


def mask_entropy_loss(mask):
    """
    计算掩码的熵，防止其塌缩为全0或全1。
    """
    eps = 1e-6
    # 计算熵的公式
    entropy = -mask * torch.log(mask + eps) - (1 - mask) * torch.log(1 - mask + eps)
    return entropy.mean()


class CorrectorLoss(nn.Module):
    """
    为 AsynchronousFeatureCorrector 模块设计的专属损失函数。
    """

    def __init__(self, args):
        super(CorrectorLoss, self).__init__()
        # 从配置中读取各项损失的权重
        self.loss_weights = args.get('weights', {})
        self.w_recon = self.loss_weights.get('recon', 1.0)
        self.w_tv = self.loss_weights.get('tv', 0.1)
        self.w_mag = self.loss_weights.get('mag', 0.01)
        self.w_entropy = self.loss_weights.get('entropy', 0.001)
        self.loss_dict = {}

    def forward(self, corrected_features, gt_features, offset, mask):
        """
        计算总的补偿损失。

        参数:
            corrected_features (torch.Tensor): 补偿模块输出的对齐后特征。
            gt_features (torch.Tensor):        作为监督信号的真值特征。
            offset (torch.Tensor):             预测的偏移场。
            mask (torch.Tensor):               预测的调制掩码。
        """
        # 1. 特征重建损失 (主损失)
        loss_recon = F.l1_loss(corrected_features, gt_features)

        # 2. 正则化损失
        loss_tv = total_variation_loss(offset)
        loss_mag = offset_magnitude_loss(offset)
        loss_entropy = mask_entropy_loss(mask)

        # 3. 加权求和
        total_loss = (self.w_recon * loss_recon +
                      self.w_tv * loss_tv +
                      self.w_mag * loss_mag +
                      self.w_entropy * loss_entropy)

        # 记录各项损失以方便调试和监控
        self.loss_dict = {
            'total_corr_loss': total_loss,
            'corr_recon': loss_recon,
            'corr_tv': loss_tv,
            'corr_mag': loss_mag,
            'corr_entropy': loss_entropy
        }

        return total_loss

    def logging(self, writer, epoch, batch_id, batch_len):
        """
        将补偿损失记录到 TensorBoard。
        """
        if writer is None:
            return

        base_step = epoch * batch_len + batch_id
        for name, value in self.loss_dict.items():
            writer.add_scalar('corrector_loss/' + name, value.item(), base_step)