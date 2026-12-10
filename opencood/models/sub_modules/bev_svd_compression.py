import torch
import torch.nn as nn
import torch.nn.functional as F

class SVDCompressor:
    def __init__(self, rank):
        self.rank = rank

    def compress(self, F):
        """
        F: Tensor of shape (B, C, H, W)
        Return: list of (U_r, S_r, Vt_r)
        """
        B, C, H, W = F.shape
        F = F.view(B, C, -1)  # (B, C, H*W)
        compressed = []
        for b in range(B):
            U, S, Vt = torch.linalg.svd(F[b], full_matrices=False)
            compressed.append((
                U[:, :self.rank],    # (C, r)
                S[:self.rank],       # (r,)
                Vt[:self.rank, :]    # (r, H*W)
            ))
        return compressed

    def batch_format(self, compressed):
        U_batch = torch.stack([x[0] for x in compressed])  # (B, C, r)
        S_batch = torch.stack([x[1] for x in compressed])  # (B, r)
        Vt_batch = torch.stack([x[2] for x in compressed]) # (B, r, H*W)
        return U_batch, S_batch, Vt_batch


class SVDRobustEnhancer(nn.Module):
    """ 增强SVD分量的鲁棒性 """

    def __init__(self, C, H, W, rank):
        super().__init__()
        self.rank = rank

        # U增强网络 (C, r) -> (C, r)
        self.U_net = nn.Sequential(
            nn.Linear(C, 128),
            nn.ReLU(),
            nn.Linear(128, C)
        )

        # Vt增强网络 (r, HW) -> (r, HW)
        self.Vt_net = nn.Sequential(
            nn.Linear(H * W, 256),
            nn.ReLU(),
            nn.Linear(256, H * W)
        )

        # S增强网络 (r,) -> (r,)
        self.S_net = nn.Sequential(
            nn.Linear(rank, 64),
            nn.ReLU(),
            nn.Linear(64, rank)
        )

    def forward(self, U, S, Vt):
        B = U.shape[0]

        # 增强U分量
        U = U + self.U_net(U.permute(0, 2, 1)).permute(0, 2, 1)  # (B, C, r)

        # 增强Vt分量
        Vt = Vt + self.Vt_net(Vt.view(B, self.rank, -1)).view(B, self.rank, -1)  # (B, r, HW)

        # 增强S分量
        S = S + self.S_net(S)  # (B, r)

        return U, S, Vt


class NeuralDecoder(nn.Module):
    def __init__(self, C, H, W, rank):
        super().__init__()
        self.C, self.H, self.W, self.rank = C, H, W, rank
        self.enhancer = SVDRobustEnhancer(C, H, W, rank)

    def forward(self, U, S, Vt):
        # 1. 通过增强网络提升鲁棒性
        U_enhanced, S_enhanced, Vt_enhanced = self.enhancer(U, S, Vt)

        # 2. 标准SVD恢复
        S_diag = torch.diag_embed(S_enhanced)  # (B, r, r)
        reconstruction = torch.bmm(U_enhanced, torch.bmm(S_diag, Vt_enhanced))  # (B, C, H*W)
        return reconstruction.view(-1, U.shape[1], self.H, self.W)


def mask_loss_token(U, S, Vt, loss_ratio=0.2, mode='random'):
    """
    模拟通信中 token 丢失的影响。

    Args:
        U: (B, C, r)
        S: (B, r)
        Vt: (B, r, HW)
        loss_ratio: float, 丢失比例，例如 0.2 表示丢失 20%
        mode: str, 丢失方式 ['random', 'semantic_topk', 'semantic_lowk']

    Returns:
        masked_U, masked_S, masked_Vt with same shape
    """

    B, C, r = U.shape
    HW = Vt.shape[2]
    device = U.device

    mask = torch.ones((B, r), dtype=torch.float32, device=device)

    if mode == 'random':
        for b in range(B):
            loss_num = int(r * loss_ratio)
            drop_ids = torch.randperm(r)[:loss_num]
            mask[b, drop_ids] = 0.0

    elif mode == 'semantic_topk':
        # 丢失前 loss_ratio 比例最大能量的 S（主成分） → 最破坏性测试
        scores = torch.abs(S)  # (B, r)
        threshold = int(r * loss_ratio)
        _, idx = torch.topk(scores, threshold, dim=1)
        for b in range(B):
            mask[b, idx[b]] = 0.0

    elif mode == 'semantic_lowk':
        # 丢失最低能量的成分（弱影响），模拟语义压缩中忽略非关键成分
        scores = torch.abs(S)
        threshold = int(r * loss_ratio)
        _, idx = torch.topk(scores, threshold, dim=1, largest=False)
        for b in range(B):
            mask[b, idx[b]] = 0.0

    else:
        raise ValueError(f"Unsupported mask mode: {mode}")

    # 应用 mask
    mask_exp_U = mask.unsqueeze(1)  # (B, 1, r)
    mask_exp_Vt = mask.unsqueeze(2)  # (B, r, 1)

    U_masked = U * mask_exp_U  # (B, C, r)
    S_masked = S * mask  # (B, r)
    Vt_masked = Vt * mask_exp_Vt  # (B, r, HW)

    return U_masked, S_masked, Vt_masked


# 示例流程
def svd_pipeline(F, rank=64):
    device = F.device
    B, C, H, W = F.shape
    compressor = SVDCompressor(rank)
    compressed = compressor.compress(F)
    U, S, Vt = compressor.batch_format(compressed)

    U_masked, S_masked, Vt_masked = mask_loss_token(U, S, Vt, loss_ratio=0, mode='random')

    U_masked = U_masked.to(device)
    S_masked = S_masked.to(device)
    Vt_masked = Vt_masked.to(device)

    decoder = NeuralDecoder(C, H, W, rank).to(device)
    output = decoder(U_masked, S_masked, Vt_masked)  # (B, C, H, W)
    error = torch.norm(F - output) / torch.norm(F)
    print(f"样本相对重构误差: {error:.4f}")
    return output


if __name__ == "__main__":
    # 示例输入
    B, C, H, W = 2, 256, 48, 176
    bev_feat = torch.randn(B, C, H, W)

    # 执行压缩 + 解码流程
    output = svd_pipeline(bev_feat, rank=32)

    error = torch.norm(bev_feat - output) / torch.norm(bev_feat)
    print(f"样本相对重构误差: {error:.4f}")

    # 验证输出形状
    print(output.shape)  # torch.Size([2, 256, 48, 176])
