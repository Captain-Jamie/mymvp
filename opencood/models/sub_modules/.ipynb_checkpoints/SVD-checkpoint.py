import torch


def svd_compress_adaptive_batch(F: torch.Tensor, energy_threshold=0.95):
    """
    对输入BEV特征F进行SVD压缩并自动选择最小r使得累计能量超过energy_threshold。
    F: torch.Tensor, shape (B, D, H, W)
    energy_threshold: float, 能量保留阈值，默认0.95

    返回:
      F_approx: 压缩还原后的张量，shape同F
      ranks: List[int], 每个样本选定的秩r
    """
    B, D, H, W = F.shape
    F_approx_list = []
    ranks = []

    for b in range(B):
        Fb = F[b].reshape(D, H * W)  # 展平为二维矩阵

        # SVD分解
        U, S, Vt = torch.linalg.svd(Fb, full_matrices=False)

        # 计算累计能量比
        energy = (S ** 2).cumsum(dim=0) / (S ** 2).sum()

        # 找满足阈值的最小r
        r = torch.searchsorted(energy, energy_threshold).item() + 1
        r = min(r, 128)
        r = max(r, 8)

        # 截断重构
        U_r = U[:, :r]
        S_r = S[:r]
        Vt_r = Vt[:r, :]
        Fb_approx = U_r @ torch.diag(S_r) @ Vt_r

        # 恢复形状
        Fb_approx = Fb_approx.view(D, H, W)

        F_approx_list.append(Fb_approx)
        ranks.append(r)

    F_approx = torch.stack(F_approx_list, dim=0)

    print(f"选定的秩r列表: {ranks}")
    error = torch.norm(F - F_approx) / torch.norm(F)
    print(f"样本相对重构误差: {error:.4f}")

    return F_approx, ranks


# 测试示例
if __name__ == "__main__":
    B, D, H, W = 2, 256, 48, 176
    F = torch.randn(B, D, H, W).cuda()
    energy_threshold = 0.95

    F_approx, ranks = svd_compress_adaptive_batch(F, energy_threshold)

    print(f"选定的秩r列表: {ranks}")
    print(f"输入形状: {F.shape}")
    print(f"输出形状: {F_approx.shape}")

    for i in range(B):
        error = torch.norm(F[i] - F_approx[i]) / torch.norm(F[i])
        print(f"样本{i}相对重构误差: {error:.4f}")
