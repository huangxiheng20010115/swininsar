# -----------------------------------------------------------------------------------
# SwinIR: Image Restoration Using Swin Transformer, https://arxiv.org/abs/2108.10257
# Originally Written by Ze Liu, Modified by Jingyun Liang.
# -----------------------------------------------------------------------------------

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.layers import DropPath, to_2tuple, trunc_normal_


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}'

    def flops(self, N):
        # calculate flops for 1 window with token length of N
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


class SwinTransformerBlock(nn.Module):
    r""" Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            attn_mask = self.calculate_mask(self.input_resolution)
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def calculate_mask(self, x_size):
        # calculate attention mask for SW-MSA
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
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

        mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape
        # assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA (to be compatible for testing on images whose shapes are the multiple of window size
        if self.input_resolution == x_size:
            attn_windows = self.attn(x_windows, mask=self.attn_mask)  # nW*B, window_size*window_size, C
        else:
            attn_windows = self.attn(x_windows, mask=self.calculate_mask(x_size).to(x.device))

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        # norm1
        flops += self.dim * H * W
        # W-MSA/SW-MSA
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        # norm2
        flops += self.dim * H * W
        return flops


class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x

    def extra_repr(self) -> str:
        return f"input_resolution={self.input_resolution}, dim={self.dim}"

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.dim
        flops += (H // 2) * (W // 2) * 4 * self.dim * 2 * self.dim
        return flops


class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, x_size, use_reentrant=False)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops


class RSTB(nn.Module):
    """Residual Swin Transformer Block (RSTB).

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        img_size: Input image size.
        patch_size: Patch size.
        resi_connection: The convolutional block before residual connection.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 img_size=224, patch_size=4, resi_connection='1conv'):
        super(RSTB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.norm = norm_layer(dim)
        self.residual_group = BasicLayer(dim=dim,
                                         input_resolution=input_resolution,
                                         depth=depth,
                                         num_heads=num_heads,
                                         window_size=window_size,
                                         mlp_ratio=mlp_ratio,
                                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                                         drop=drop, attn_drop=attn_drop,
                                         drop_path=drop_path,
                                         norm_layer=norm_layer,
                                         downsample=downsample,
                                         use_checkpoint=use_checkpoint)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                                      nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=1, in_chans=dim, embed_dim=dim,
            norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=dim, embed_dim=dim,
            norm_layer=None)

    # def forward(self, x, x_size):
    #     return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x

    def forward(self, x, x_size):
        """
        前向传播，添加每一步输出的 shape 打印。
        
        Args:
            x: 输入特征图 (B, C, H, W)
            x_size: 输入特征图尺寸 (H, W)
        
        Returns:
            output: 输出特征图 (B, C, H, W)
        """
        # Step 1: 通过残差组处理
        residual_group_result = self.residual_group(x, x_size)
        #print(f"After residual_group: {residual_group_result.shape}")  # 输出 shape

        # Step 2: 将残差组输出还原到全局特征图
        patch_unembed_result = self.patch_unembed(residual_group_result, x_size)
        #print(f"After patch_unembed: {patch_unembed_result.shape}")  # 输出 shape

        # Step 3: 卷积提取特征
        conv_result = self.conv(patch_unembed_result)
        #print(f"After convolution: {conv_result.shape}")  # 输出 shape

        # Step 4: 将特征图分块（patch embedding）
        patch_embed_result = self.patch_embed(conv_result)
        #print(f"After patch_embed: {patch_embed_result.shape}")  # 输出 shape

        # Step 5: 跳跃连接，融合原始输入特征
        output = patch_embed_result + x
        #print(f"After skip connection (final output): {output.shape}")  # 输出 shape

        return output

    def flops(self):
        flops = 0
        flops += self.residual_group.flops()
        H, W = self.input_resolution
        flops += H * W * self.dim * self.dim * 9
        flops += self.patch_embed.flops()
        flops += self.patch_unembed.flops()

        return flops

class CRSTB(nn.Module):
    """Residual Swin Transformer Block (RSTB).

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        img_size: Input image size.
        patch_size: Patch size.
        resi_connection: The convolutional block before residual connection.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 img_size=224, patch_size=4, resi_connection='1conv'):
        super(CRSTB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.norm = norm_layer(dim)
        self.residual_group = BasicLayer(dim=dim,
                                         input_resolution=input_resolution,
                                         depth=depth,
                                         num_heads=num_heads,
                                         window_size=window_size,
                                         mlp_ratio=mlp_ratio,
                                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                                         drop=drop, attn_drop=attn_drop,
                                         drop_path=drop_path,
                                         norm_layer=norm_layer,
                                         downsample=downsample,
                                         use_checkpoint=use_checkpoint)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                                      nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.patch_embed = ColumnPatchEmbed(
            img_size=img_size, patch_size=1, in_chans=dim, embed_dim=dim,
            norm_layer=None)

        self.patch_unembed = ColumnPatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=dim, embed_dim=dim,
            norm_layer=None)

    # def forward(self, x, x_size):
    #     return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x

    def forward(self, x, x_size):
        """
        前向传播，添加每一步输出的 shape 打印。
        
        Args:
            x: 输入特征图 (B, C, H, W)
            x_size: 输入特征图尺寸 (H, W)
        
        Returns:
            output: 输出特征图 (B, C, H, W)
        """
        # Step 1: 通过残差组处理
        residual_group_result = self.residual_group(x, x_size)
        #print(f"After residual_group: {residual_group_result.shape}")  # 输出 shape

        # Step 2: 将残差组输出还原到全局特征图
        patch_unembed_result = self.patch_unembed(residual_group_result, x_size)
        #print(f"After patch_unembed: {patch_unembed_result.shape}")  # 输出 shape

        # Step 3: 卷积提取特征
        conv_result = self.conv(patch_unembed_result)
        #print(f"After convolution: {conv_result.shape}")  # 输出 shape

        # Step 4: 将特征图分块（patch embedding）
        patch_embed_result = self.patch_embed(conv_result)
        #print(f"After patch_embed: {patch_embed_result.shape}")  # 输出 shape

        # Step 5: 跳跃连接，融合原始输入特征
        output = patch_embed_result + x
        #print(f"After skip connection (final output): {output.shape}")  # 输出 shape

        return output

    def flops(self):
        flops = 0
        flops += self.residual_group.flops()
        H, W = self.input_resolution
        flops += H * W * self.dim * self.dim * 9
        flops += self.patch_embed.flops()
        flops += self.patch_unembed.flops()

        return flops

class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if patch_size[0] == 1 and patch_size[1] == 1:
            stride = (1, 1)
            padding = (0, 0)
        else:
            stride = (patch_size[0] // 2, patch_size[1] // 2)
            padding = (patch_size[0] // 4, patch_size[1] // 4)
        
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=padding
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

class ColumnPatchEmbed(nn.Module):
    """
    Column-wise Patch Embedding (Extract Features Along Columns)

    Args:
        img_size (int): Image size. Default: 224.
        patch_size (int): Patch token size (H, W). Default: (4, 4).
        in_chans (int): Number of input channels. Default: 3.
        embed_dim (int): Embedding dimension. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None.
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if patch_size[0] == 1 and patch_size[1] == 1:
            stride = (1, 1)
            padding = (0, 0)
        else:
            stride = (patch_size[0] // 2, patch_size[1] // 2)
            padding = (patch_size[0] // 4, patch_size[1] // 4)
        
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=padding
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape

        # 🔹 先用 Conv2D 生成标准 Patch
        x = self.proj(x)  # [B, embed_dim, H/P, W/P]

        # 🔹 交换 H/W，使得列优先
        x = x.permute(0, 1, 3, 2).contiguous()  # [B, embed_dim, W/P, H/P]

        # 🔹 变为序列：每列拼接
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]

        if self.norm is not None:
            x = self.norm(x)

        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

class PatchUnEmbed(nn.Module):
    """
    Standard Patch Unembedding (Row-first)

    Args:
        img_size (int or tuple): Original Image size (H, W).
        patch_size (int): Patch size (H_p, W_p).
        embed_dim (int): Embedding dimension.
        in_chans (int): Number of channels of reconstructed image.
    """

    def __init__(self, img_size=256, patch_size=4, embed_dim=96, in_chans=1, norm_layer=None):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.embed_dim = embed_dim
        self.in_chans = in_chans
        self.patches_resolution = (
            self.img_size[0] // self.patch_size[0],
            self.img_size[1] // self.patch_size[1]
        )


    def forward(self, x, x_size):
        """
        Args:
            x: Tensor shape [B, num_patches, embed_dim]
            x_size: Tuple (H, W), 原始图像的高宽（如256x256）
        
        Returns:
            Tensor shape [B, in_chans, H, W]
        """
        B, N, C = x.shape
        H, W = x_size
        h, w = H , W 

        assert N == h * w, f"Expected {h*w} patches, got {N}"

        x = x.transpose(1, 2).contiguous().view(B, self.embed_dim, h, w)

        return x

import torch.nn as nn
from einops import rearrange
from timm.layers import to_2tuple

class last_PatchUnEmbed(nn.Module):
    """
    Complete Patch Unembedding with PixelShuffle Upsampling (High Quality)

    Args:
        img_size (int/tuple): Original image size (H, W)
        patch_size (int/tuple): Patch size
        embed_dim (int): Embedding dimension from PatchEmbed
        in_chans (int): Output channels
    """
    def __init__(self, img_size=256, patch_size=4, embed_dim=96, in_chans=1, norm_layer=None):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.embed_dim = embed_dim
        self.in_chans = in_chans
        scale = self.patch_size[0]//2  # 假设H=W，P_h = P_w

        layers = []
        for _ in range(int(math.log2(scale))):
            layers.append(nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False))
            layers.append(nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(embed_dim, in_chans, kernel_size=3, padding=1))
        self.upsample = nn.Sequential(*layers)


    def forward(self, x, x_size):
        """
        Args:
            x: (B, num_patches, embed_dim) → 如 (1, 4096, 96)
            x_size: 原始图像尺寸 (H, W) → 如 (256, 256)
        
        Returns:
            (B, in_chans, H, W) → 如 (1, 1, 256, 256)
        """
        B, N, C = x.shape
        H, W = x_size

        # 自动推断特征图尺寸
        h = int(math.sqrt(N))
        w = N // h
        assert h * w == N, f"Cannot reshape {N} tokens into 2D grid (got h={h}, w={w})"

        # 变成 [B, C, H', W'] 的列优先布局
        x = x.transpose(1, 2).contiguous().view(B, C, h, w)

        # 上采样 & 裁剪到指定输出尺寸
        x = self.upsample(x)       # e.g. (1, 1, 256, 256)


        return x

class ColumnPatchUnEmbed(nn.Module):
    """
    Standard Patch Unembedding (Row-first)

    Args:
        img_size (int or tuple): Original Image size (H, W).
        patch_size (int): Patch size (H_p, W_p).
        embed_dim (int): Embedding dimension.
        in_chans (int): Number of channels of reconstructed image.
    """

    def __init__(self, img_size=256, patch_size=4, embed_dim=96, in_chans=1, norm_layer=None):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.embed_dim = embed_dim
        self.in_chans = in_chans
        self.patches_resolution = (
            self.img_size[0] // self.patch_size[0],
            self.img_size[1] // self.patch_size[1]
        )


    def forward(self, x, x_size):
        """
        Args:
            x: Tensor shape [B, num_patches, embed_dim]
            x_size: Tuple (H, W), 原始图像的高宽（如256x256）
        
        Returns:
            Tensor shape [B, in_chans, H, W]
        """
        B, N, C = x.shape
        H, W = x_size
        h, w = H , W 

        assert N == h * w, f"Expected {h*w} patches, got {N}"

        x = x.transpose(1, 2).contiguous().view(B, self.embed_dim, h, w)
        x = x.permute(0, 1, 3, 2)

        return x

class last_ColumnPatchUnEmbed(nn.Module):
    """
    Complete Patch Unembedding with Upsampling

    Args:
        img_size (int/tuple): Original image size (H, W)
        patch_size (int/tuple): Patch size used in PatchEmbed (H_p, W_p)
        embed_dim (int): Embedding dimension from PatchEmbed
        in_chans (int): Target output channels (n)
        norm_layer (nn.Module, optional): Normalization layer
    """

    def __init__(self, img_size=256, patch_size=4, embed_dim=96, in_chans=1, norm_layer=None):
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)  # 关键修正：使用 patch_size 参数
        self.embed_dim = embed_dim
        self.in_chans = in_chans
        scale = self.patch_size[0]//2  # 假设H=W，P_h = P_w

        layers = []
        for _ in range(int(math.log2(scale))):
            layers.append(nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False))
            layers.append(nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(embed_dim, in_chans, kernel_size=3, padding=1))
        self.upsample = nn.Sequential(*layers)
        
        


    def forward(self, x, x_size):
        """
        Args:
            x: (B, num_patches, embed_dim) → 如 (1, 4096, 96)
            x_size: 原始图像尺寸 (H, W) → 如 (256, 256)
        
        Returns:
            (B, in_chans, H, W) → 如 (1, 1, 256, 256)
        """
        B, N, C = x.shape
        H, W = x_size

        # 自动推断特征图尺寸
        h = int(math.sqrt(N))
        w = N // h
        assert h * w == N, f"Cannot reshape {N} tokens into 2D grid (got h={h}, w={w})"

        # 变成 [B, C, H', W'] 的列优先布局
        x = x.transpose(1, 2).contiguous().view(B, C, h, w)
        x = x.permute(0, 1, 3, 2)  # 列优先还原

        # 上采样 & 裁剪到指定输出尺寸
        x = self.upsample(x)       # e.g. (1, 1, 256, 256)


        return x

class FeatureExtraction(nn.Module):
    def __init__(self, in_chans, embed_dim):
        super().__init__()

        # 局部特征提取
        self.conv3x3_1 = nn.Conv2d(in_chans, embed_dim, kernel_size=3, stride=1, padding=1)
        self.gelu = nn.GELU()
        self.GN = nn.GroupNorm(1, embed_dim)

        # 全局特征提取
        self.dwconv7x7 = nn.Conv2d(embed_dim, embed_dim, kernel_size=7, stride=1, padding=3, groups=embed_dim)

        # 通道融合
        self.conv1x1 = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1)

        # 细节增强残差
        self.conv_residual = nn.Conv2d(in_chans, embed_dim, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        residual = self.conv_residual(x)  # 细节分支

        x = self.conv3x3_1(x)
        x = self.gelu(x)
        x = self.GN(x)
        x = self.dwconv7x7(x)
        x = self.conv1x1(x)

        x = x + residual  # 残差增强

        return x

class FeatureReconstruction(nn.Module):
    def __init__(self, embed_dim, num_out_ch):
        super().__init__()
        
        # 🌟 局部特征提取（3×3 标准卷积）
        self.conv3x3_1 = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)
        self.gelu = nn.GELU()  # ConvNeXt-style 激活函数
        self.GN = nn.GroupNorm(1, embed_dim)
        # 🌟 全局特征提取（7×7 深度卷积）
        self.dwconv7x7 = nn.Conv2d(embed_dim, embed_dim, kernel_size=7, stride=1, padding=3, groups=embed_dim)

        # 🌟 通道融合（1×1 卷积）
        self.conv1x1 = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1)

        # 🌟 细节增强残差连接（额外 3×3 卷积）
        self.conv_residual = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)

        # 🌟 最终输出恢复（3×3 卷积）
        self.conv_output = nn.Conv2d(embed_dim, num_out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        residual = self.conv_residual(x)  # 细节信息分支（直接从输入提取）

        x = self.conv3x3_1(x)  # 3×3 局部特征提取
        x = self.gelu(x)  # GELU 激活
        x = self.GN(x)
        x = self.dwconv7x7(x)  # 7×7 深度卷积提取全局特征
        x = self.conv1x1(x)  # 1×1 通道融合

        x = x + residual  # 残差连接增强细节
        x = self.conv_output(x)  # 3×3 最终恢复

        return x

class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. ' 'Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """

    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.num_feat * 3 * 9
        return flops

class SwinIR3_26(nn.Module):
    r""" SwinIR
        A PyTorch impl of : `SwinIR: Image Restoration Using Swin Transformer`, based on Swin Transformer.

    Args:
        img_size (int | tuple(int)): Input image size. Default 64
        patch_size (int | tuple(int)): Patch size. Default: 1
        in_chans (int): Number of input image channels. Default: 3
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        num_heads (tuple(int)): Number of attention heads in different layers.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
        qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float): Override default qk scale of head_dim ** -0.5 if set. Default: None
        drop_rate (float): Dropout rate. Default: 0
        attn_drop_rate (float): Attention dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
        upscale: Upscale factor. 2/3/4/8 for image SR, 1 for denoising and compress artifact reduction
        img_range: Image range. 1. or 255.
        upsampler: The reconstruction reconstruction module. 'pixelshuffle'/'pixelshuffledirect'/'nearest+conv'/None
        resi_connection: The convolutional block before residual connection. '1conv'/'3conv'
    """

    def __init__(self, img_size=64, patch_size=4, in_chans=1, out_chans=1,
                 embed_dim=96, depths=[6, 6, 6, 6], num_heads=[6, 6, 6, 6],
                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, upscale=2, img_range=1., upsampler='', resi_connection='1conv',
                 **kwargs):
        super(SwinIR3_26, self).__init__()
        num_in_ch = in_chans
        num_out_ch = out_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.patch_size = patch_size

        #####################################################################################################
        ################################### 1, shallow feature extraction ###################################
        #self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)
        self.conv_first = FeatureExtraction(in_chans = num_in_ch, embed_dim = embed_dim)
        # self.conv_first = nn.Sequential(
        #     nn.Conv2d(num_in_ch, embed_dim, kernel_size=3, stride=1, padding=1),  # 3x3 基础卷积
        #     nn.GroupNorm(1, embed_dim),  # 适用于 2D 图像的归一化
        #     nn.GELU(),  # 更平滑的激活函数
        #     nn.Conv2d(embed_dim, embed_dim, kernel_size=7, stride=1, padding=3, groups=embed_dim),  # 7x7 DWConv
        #     nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1)  # 1x1 Conv 特征融合
        # )
        #####################################################################################################
        ################################### 2, deep feature extraction ######################################
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio
        # 定义 1x1 卷积层
        self.conv_1x1 = nn.Conv2d(
            in_channels=2 * embed_dim,  # 输入通道数（x1和x2拼接后为 2C）
            out_channels=embed_dim,    # 输出通道数（压缩回 C）
            kernel_size=1,                # 1x1 卷积核
            stride=1,                     # 步长为 1
            padding=0,                    # 无填充
            bias=True                     # 是否包含偏置项
        )
        # split image into non-overlapping patches
        self.first_patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.first_patch_embed.num_patches
        patches_resolution = self.first_patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # 新增列优先分支
        self.first_col_patch_embed = ColumnPatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.first_col_patch_embed.num_patches
        patches_resolution = self.first_col_patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # 新增列优先分支
        self.col_patch_embed = ColumnPatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.col_patch_embed.num_patches
        patches_resolution = self.col_patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # merge non-overlapping patches into image
        self.patch_unembed = last_PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # merge non-overlapping patches into image
        self.colpatch_unembed = last_ColumnPatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        
        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed1 = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed1, std=.02)

        # 生成列优先的绝对位置编码
        if self.ape:
            # 初始化位置编码参数（按列优先顺序）
            self.absolute_pos_embed2 = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed2, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build Residual Swin Transformer blocks (RSTB)
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = RSTB(dim=embed_dim,
                         input_resolution=(patches_resolution[0],
                                           patches_resolution[1]),
                         depth=depths[i_layer],
                         num_heads=num_heads[i_layer],
                         window_size=window_size,
                         mlp_ratio=self.mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],  # no impact on SR results
                         norm_layer=norm_layer,
                         downsample=None,
                         use_checkpoint=use_checkpoint,
                         img_size=img_size,
                         patch_size=patch_size,
                         resi_connection=resi_connection

                         )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # build Col Residual Swin Transformer blocks (CRSTB)
        self.Clayers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = CRSTB(dim=embed_dim,
                         input_resolution=(patches_resolution[0],
                                           patches_resolution[1]),
                         depth=depths[i_layer],
                         num_heads=num_heads[i_layer],
                         window_size=window_size,
                         mlp_ratio=self.mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale,
                         drop=drop_rate, attn_drop=attn_drop_rate,
                         drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],  # no impact on SR results
                         norm_layer=norm_layer,
                         downsample=None,
                         use_checkpoint=use_checkpoint,
                         img_size=img_size,
                         patch_size=patch_size,
                         resi_connection=resi_connection

                         )
            self.Clayers.append(layer)
        self.norm = norm_layer(self.num_features)

        # build the last conv layer in deep feature extraction
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                                                 nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                                 nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        #####################################################################################################
        ################################ 3, high quality image reconstruction ################################
        if self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                      nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch,
                                            (patches_resolution[0], patches_resolution[1]))
        elif self.upsampler == 'nearest+conv':
            # for real-world SR (less artifacts)
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                      nn.LeakyReLU(inplace=True))
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            if self.upscale == 4:
                self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            # for image denoising and JPEG compression artifact reduction
            #self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)
            self.conv_last = FeatureReconstruction( embed_dim=embed_dim, num_out_ch=num_out_ch)
            # self.conv_last = nn.Sequential(
            #     nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1),  # 3x3 基础卷积
            #     nn.GELU(),  # ConvNeXt-style 激活函数
            #     nn.Conv2d(embed_dim, embed_dim, kernel_size=7, stride=1, padding=3, groups=embed_dim),  # 7x7 DWConv
            #     nn.Conv2d(embed_dim, embed_dim, kernel_size=1, stride=1),  # 1x1 Conv 融合特征
            #     nn.Conv2d(embed_dim, num_out_ch, kernel_size=3, stride=1, padding=1)  # 3x3 输出恢复
            # )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward_features(self, x):
        """
        前向传播的特征提取部分，包含中间形状打印。

        Args:
            x: 输入图像张量，形状为 (B, C, H, W)

        Returns:
            x: 输出特征张量，形状为 (B, C, H, W)
        """
        # 记录输入尺寸
        x_size = (x.shape[2], x.shape[3])  # (H, W)
        stride = self.patch_size // 2
        padding = self.patch_size // 4
        patch_x_size = (
            (x.shape[2] + 2 * padding - self.patch_size) // stride + 1,
            (x.shape[3] + 2 * padding - self.patch_size) // stride + 1
        )
        #print(f"Input shape: {x.shape}")  # 输入 shape (B, C, H, W)

        # Step 1: Patch Embedding
        x1 = self.first_patch_embed(x)
        #print(f"After patch_embed: {x1.shape}")  # 输出 shape (B, L, C)，L 是序列长度

        # Step 1: Patch Embedding
        x2 = self.first_col_patch_embed(x)
        #print(f"After patch_embed: {x2.shape}")  # 输出 shape (B, L, C)，L 是序列长度

        # Step 2: 绝对位置编码 (如果启用)
        if self.ape:
            x1 = x1 + self.absolute_pos_embed1
            #print(f"After absolute position embedding: {x1.shape}")  # 输出 shape

        # Step 2: 绝对位置编码 (如果启用)
        if self.ape:
            x2 = x2 + self.absolute_pos_embed2
            #print(f"After absolute position embedding: {x2.shape}")  # 输出 shape

        # Step 3: Dropout
        x1 = self.pos_drop(x1)
        #print(f"After positional dropout: {x1.shape}")  # 输出 shape

        # Step 3: Dropout
        x2 = self.pos_drop(x2)
        #print(f"After positional dropout: {x2.shape}")  # 输出 shape

        # Step 4: 通过各层 Transformer Layer
        for i, layer in enumerate(self.layers):
            x1 = layer(x1, patch_x_size)
            #print(f"After layer {i + 1}: {x1.shape}")  # 输出 shape

        # Step 4: 通过各层 Transformer Layer
        for i, layer in enumerate(self.Clayers):
            x2 = layer(x2, patch_x_size)
            #print(f"After layer {i + 1}: {x2.shape}")  # 输出 shape

        # Step 5: 归一化层
        x1 = self.norm(x1)  # (B, L, C)
        #print(f"After normalization: {x1.shape}")  # 输出 shape (B, L, C)

        # Step 5: 归一化层
        x2 = self.norm(x2)  # (B, L, C)
        #print(f"After normalization: {x2.shape}")  # 输出 shape (B, L, C)

        # Step 6: Patch Unembedding
        x1 = self.patch_unembed(x1, x_size)
        #print(f"After patch_unembed: {x1.shape}")  # 输出 shape (B, C, H, W)

        # Step 6: Patch Unembedding
        x2 = self.colpatch_unembed(x2, x_size)
        #print(f"After patch_unembed: {x2.shape}")  # 输出 shape (B, C, H, W)

        # 融合方式：通道拼接后压缩
        x = torch.cat([x1, x2], dim=1)  # 输出 shape (B, 2C, H, W)
        x = self.conv_1x1(x)            # 用 1x1 卷积将通道数从 2C 压缩回 C
        #print(f"After fusion: {x.shape}")  # 输出 shape (B, C, H, W)

        return x
    def forward(self, x):
        H, W = x.shape[2:]
        x = self.check_image_size(x)
        
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        if self.upsampler == 'pixelshuffle':
            # for classical SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.upsample(x)
        elif self.upsampler == 'nearest+conv':
            # for real-world SR
            x = self.conv_first(x)
            x = self.conv_after_body(self.forward_features(x)) + x
            x = self.conv_before_upsample(x)
            x = self.lrelu(self.conv_up1(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            if self.upscale == 4:
                x = self.lrelu(self.conv_up2(torch.nn.functional.interpolate(x, scale_factor=2, mode='nearest')))
            x = self.conv_last(self.lrelu(self.conv_hr(x)))
        else:
            # for image denoising and JPEG compression artifact reduction
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            x = x + self.conv_last(res)

        x = x / self.img_range + self.mean

        return x[:, :, :H*self.upscale, :W*self.upscale]

    def flops(self):
        flops = 0
        H, W = self.patches_resolution
        flops += H * W * 3 * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        flops += H * W * 3 * self.embed_dim * self.embed_dim
        flops += self.upsample.flops()
        return flops


if __name__ == '__main__':

    height = 256 
    width = 256 

    model = SwinIR3_26(upscale=1, in_chans=1,patch_size=4, img_size=256, window_size=8,
                    img_range=1., depths=[3, 3, 3, 3], embed_dim=96, num_heads=[6, 6, 6, 6],
                    mlp_ratio=2, upsampler='', resi_connection='1conv', use_checkpoint=True)   
    print(model)
    print(height, width)

    x = torch.randn((1, 1, height, width))
    x = model(x)
    print(x.shape)

"""
SwinIR3_26 Model Structure Overview
=====================================

Input tensor shape format: (B, C, H, W)
- B: batch size
- C: channel count (in_chans, e.g., 1 for grayscale)
- H, W: height and width of the image (e.g., 256x256)

1 Input Stage
--------------------------
Input: x ∈ (B, 1, H, W)

After FeatureExtraction:
    - Conv3x3 for local features
    - DWConv7x7 for global features
    - Conv1x1 for channel fusion
Output: x ∈ (B, 96, H, W)

2 Patch Embedding (two branches: row-first and column-first)
--------------------------
x1 = PatchEmbed(x) (row-first):
    - Conv2d with kernel=patch_size, stride=patch_size//2
    - Flatten → (B, L, C) = (B, H'*W', 96)

x2 = ColumnPatchEmbed(x) (column-first):
    - Same as above, but transposed H/W → still (B, L, C)

Note:
H' = (H + 2 * padding - patch_size) // stride + 1
   ≈ H / 2  (if patch_size=4, stride=2)

Example:
x1.shape == (B, 64*64, 96)

3 Positional Encoding (if enabled), Dropout

4 Swin Transformer Layers (separate for row-first and column-first)
--------------------------
Each layer:
- Input: x ∈ (B, L, C)
- Treated as (B, H', W', C) for WindowAttention
- Output remains: (B, L, C)

Semantic enhancement with unchanged shape

5 Patch UnEmbedding
--------------------------
x1 = PatchUnEmbed(x1) → (B, 96, H', W')
x2 = ColumnPatchUnEmbed(x2) → (B, 96, W', H') → transpose → (B, 96, H', W')

Note: H', W' are still downsampled resolutions (e.g., 64x64)

6 Feature Fusion
--------------------------
Channel concatenation:
x = torch.cat([x1, x2], dim=1) → (B, 192, H', W')
x = Conv1x1(x) → (B, 96, H', W')

7 Residual Connection + conv_after_body
--------------------------
x = x + conv_after_body(x)

8 Final Reconstruction (denoising mode)
--------------------------
conv_last is FeatureReconstruction:
    - Multi-conv for final feature mapping
    - Output channels = 1
x = x + conv_last(res) → (B, 1, H, W)

9 Output Normalization
--------------------------
x = x / img_range + mean → Normalize back
Final output: x ∈ (B, 1, H, W)

Shape Trace (for 256×256 input):
--------------------------------------------------
Input:            (B, 1, 256, 256)
↓ FeatureExtract  (B, 96, 256, 256)
↓ PatchEmbed      (B, 4096, 96)  (patch_size=4, stride=2)
↓ Transformer     (B, 4096, 96)
↓ PatchUnEmbed    (B, 96, 64, 64)
↓ Fusion + Conv1x1 (B, 96, 64, 64)
↓ conv_last       (B, 1, 256, 256) (restore to full resolution)

Note:
- PatchUnEmbed uses bilinear + Conv to upsample.
"""
