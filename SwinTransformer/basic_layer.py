import torch.nn as nn
import torch 
from swin_transformer_block import SwinTransformerBlock
import torch.utils.checkpoint as checkpoint


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4, qkv_bias=True, qk_scale=None, drop=0, attn_drop=0.,
                 drop_path=0, norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 fused_window_process=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # depth 만큼 SwinTransformerBlck을 쌓습니다.
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, input_resolution=input_resolution,
                num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                fused_window_process=fused_window_process)
                for i in range(depth)
        ])

        if downsample is not None : 
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else : 
            self.downsample = None 

    def forward(self,x):
        for blk in self.blocks : 
            if self.use_checkpoint:
                x = checkpoint.chekpoint(blk, x)
            else :
                x = blk(x)
        if self.downsample is not None : 
            x = self.downsample(x)
        return x 