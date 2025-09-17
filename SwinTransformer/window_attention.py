import torch
import torch.nn as nn 
from timm.models.layers import trunc_normal_


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_head, qkv_bias=True, qk_scale=None, attn_drop=0, proj_drop=0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_head = num_head
        head_dim = dim // num_head
        self.scale = qk_scale or head_dim ** -0.5

        # relative_position_bias_table (window_size=7가정)
        """
            window 내에서 x,y각각 표현 가능한 상대적 위치는 [-6,6] 입니다. 
            즉, 각 좌표별로 13가지의 조합이 가능하기에 이 둘을 곱한 169개의 조합이 가능합니다.
            그래서 각 head별로 169개의 상대좌표 표현 테이블을 생성하기 위해서 아래와 같은 수식을 활용하게 됩니다.
        """
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2*window_size[0]-1) * (2 * window_size[1] -1) , num_head)
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        # [0], [1]로 각 차원에 접근하기 위해서 stack() 활용
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        # coords_flatten 예시 값.
        # tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2],
        #          [0, 1, 2, 0, 1, 2, 0, 1, 2]])
        coords_flatten = torch.flatten(coords, 1)
        # relative_coords ( window_size=7인 경우 ) [2,49,49]  
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        # [2,49,49] -> [49, 49, 2]로 변경 
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        # [-6 ~ 6] 까지의 값들에 + 6을 진행하여 [0, 12] 까지의 양수로 치환한다.
        relative_coords[:,:,0] += self.window_size[0] - 1
        relative_coords[:,:,1] += self.window_size[1] - 1
        # y = 0 이면 (0~13), Y=1이면 ( 14 ~ 27 ) 이런식으로 서로 겹치지 않는 양수로 만들고 1D로 표현하기 위한 작업을 진행 
        relative_coords[:,:,0] *= 2 * self.window_size[1] - 1
        # sum(-1)을 진행하여 최종적으로 [49, 49] 크기를 갖는다. ( 각 패치들의 위치 정보가 x,y를 동시에 하나의 값으로 저장 )
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # relative_position_bias_table 가중치 초기화 ( 극값이 나타나지 않도록 )
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        # B_ : 배치 * 윈도우 개수
        # N : 윈도우 사이즈 ( 주로 49 )
        # C : 임베딩 채널 
        B_, N, C = x.shape
        # qkv(x) -> [ B_, N, 3, num_h, head별 채널 ] -> [3, B_, num_h, N, head별 채널 ]
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_head, C // self.num_head).permute(2,0,3,1,4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # q,k,v 각각 [B_, num_h, N, head별 채널] 크기를 갖는다.
        q = q * self.scale
        # attn의 크기 : [ B_, num_h, N, N ]
        attn = ( q @ k.transpose(-2, -1))

        # self.relative_position_bias_table[self.relative_position_index.view(-1)] : (2401, )로 펼쳐서 각각의 위치에 맞는 index 값을 가져와 table에서 값을 가져온다.
        # 그리고 다시 view()를 통해서 원래 형태로 복원한다 ( 즉 각 위치에 맞는 bias를 가져오게 된다. )
        # 
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1
        )
        relative_position_bias = relative_position_bias.permute(2,0,1).contiguous()
        # 배치 차원을 추가하여 브로드캐스팅 적용하기 위한 unsqueeze()
        attn += relative_position_bias.unsqueeze(0)

        if mask is not None : 
            nW = mask.shape[0]
            # attn : [B_, num_heads, N, N] -> [B, num_window, num_heads, N, N ]
            # mask : [nW, N, N ] -> [1, num_window, 1, N, N]
            attn = attn.view(B_ // nW, nW, self.num_head, N, N ) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_head, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1,2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x 
    
    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}'

    def flops(self, N):
        flops = 0
        # qkv = self.qkv(x)
        flops += N * self.dim * 3 * self.dim
        # attn = (q @ k.transpose(-2, -1))
        flops += self.num_heads * N * (self.dim // self.num_heads) * N
        #  x = (attn @ v)
        flops += self.num_heads * N * N * (self.dim // self.num_heads)
        # x = self.proj(x)
        flops += N * self.dim * self.dim
        return flops