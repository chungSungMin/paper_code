import torch.nn as nn
import torch
from timm.models.layers import to_2tuple


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size) # 숫자가 1개 들어오면 복제해서 튜플로 제공, 2개가 들어오면 그대로 튜플로 제공 
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]

        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None : 
            self.norm = norm_layer(embed_dim)
        else :
            self.norm = None


    def forward(self, x):
        _, _ , H, W = x.shape

        assert H == self.img_size[0] and W == self.img_size[1], \
            f"""
                실제 입력된 이미지의 크기와 PatchEmbed 모듈이 입력으로 원하는 이미지의 크기가 다릅니다. \
                입력된 이미지의 크기 : {H, W} \n 모듈이 원하는 크기 : {self.img_size[0], self.img_size[1]}
            """
        x = self.proj(x).flatten(2).transpose(1,2)
        if self.norm is not None : 
            x = self.norm(x)
        return x 
    
    def flops(self):
        """FLops를 게산합니다. ( 연산량 계산 )

        Returns:
            float: 연산량 ( 연산 횟수 ) 
        """
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim *self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None : 
            flops += Ho * Wo * self.embed_dim
        return flops
    

if __name__ == "__main__" : 
    patch_embed_layers = PatchEmbed(norm_layer=nn.LayerNorm)

    sample_data = torch.randn(1, 3, 224, 224)
    output_tokens = patch_embed_layers(sample_data)

    print(f"입력 이미지 텐서의 크기:\t{sample_data.shape}")
    print(f"최종 출력 토큰의 크기:\t{output_tokens.shape}")




