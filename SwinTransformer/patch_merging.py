import torch.nn as nn
import torch

class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "해상도가 맞지 않습니다."
        assert H % 2 == 0 and W % 2 == 0, "resolution size가 짝수가 아닙니다."

        x = x.view(B, H, W, C)
        # 2 * 2 그리드 기준으로 
        x0 = x[:, 0::2, 0::2, :] # 왼쪽 위
        x1 = x[:, 1::2, 0::2, :] # 왼쪽 아래
        x2 = x[:, 0::2, 1::2, :] # 오른쪽 위
        x3 = x[:, 1::2, 1::2, :] # 오른쪽 아래

        x = torch.cat([x0,x1,x2,x3], -1) # 최종적으로 [B, H//2, W//2, 4C] 크기를 갖게 되고, 하나의 pixel이 2 * 2를 대체한다.
        x = x.view(B, -1, 4 * C) 

        x = self.norm(x)
        x = self.reduction(x)

        return x 