import torch
import torch.nn as nn 
from timm.models.layers import to_2tuple, DropPath

from window_attention import WindowAttention
from mlp import Mlp
from window_partition import window_partition
from window_reverse import window_reverse


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 fused_window_process=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1= norm_layer(dim)

        self.attn = WindowAttention(
            dim, window_size = to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop
        )

        self.drop_path  = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp =Mlp(in_feature=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1)) 
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            # [ B_, window_size, window_size, C ] 크기를 갖는다.
            mask_windows = window_partition(img_mask, self.window_size)
            # [ _, window_size * window_size]
            mask_window = mask_windows.view(-1, self.window_size * self.window_size)
            # [_, 1, window_size, window_size ]- [_, window_size, 1, window_size]
            """attn_mask 예시
            img_mask = [
                    [0, 0, 1, 1],
                    [0, 0, 1, 1],
                    [2, 2, 3, 3],
                    [2, 2, 3, 3]
                ]

                unsqueeze(1) -> 
                [[0],
                [1],
                [2],
                [3]]

                unsqueeze(2) ->
                [[0,1,2,3]]

            broad_casting을 통해서 - 을 하게 되면 결국 서로 다른 window에서 온 값은 0이 아닌 값이 나오게 됩니다.
            이에 0이 아닌 값은 아주 작은 음수로 만들어서 softmax 통과시 거의 0값이 되도록 만들어줍니다.
            """
            attn_mask = mask_window.unsqueeze(1) - mask_window.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        else: 
            attn_mask = None

        # model의 일부지만 학습하지 않기에 register_buffer()로 저장
        self.register_buffer("attn_mask", attn_mask)
        # 최적과 코드 진행 여부
        self.fused_window_process = fused_window_process
    
    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature가 틀린 크기를 가지고 있습니다."

        shortcut = x 
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0 : 
            if not self.fused_window_process:
                shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1,2))
                '''torch.roll()
                x = torch.tensor([[0, 1, 2],
                                  [3, 4, 5],
                                  [6, 7, 8]])

                y = torch.roll(x, shifts=(-1, -1), dims=(0, 1))
                        tensor([[4, 5, 3],
                                [7, 8, 6],
                                [1, 2, 0]])
                '''
                x_windows = window_partition(shifted_x, self.window_size)
            else : 
                print("WindowProcess는 우선 처리하지 않도록 합니다.")
                shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1,2))
                x_windows = window_partition(shifted_x, self.window_size)
        else :
            shifted_x = x 
            x_windows = window_partition(shifted_x, self.window_size)
        
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        # window_attention을 진행하는 경우 mask 적용
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C )


        # shifted 된 데이터 복원
        if self.shift_size > 0 : 
            if not self.fused_window_process : 
                shifted_x = window_reverse(attn_windows, self.window_size, H, W)
                x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1,2))
            else:
                print("WindowProcess는 우선 처리하지 않도록 합니다.")
                shifted_x = window_reverse(attn_windows, self.window_size, H, W)
                x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1,2))
        else:
            shifted_x = window_reverse(attn_windows, self.window_size, H, W)
            x = shifted_x 

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        # reutnr 하는 데이터의 크기는 [B, H * W, C] 이다.
        return x


    def extra_repr(self) -> str : 
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"
    

    def flops(self):
        flops = 0 
        H, W = self.input_resolution
        flops += self.dim * H * W
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size) 
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        flops += self.dim * H * W

        return flops




