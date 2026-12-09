import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange
import math
from option import args
import importlib


class get_model(nn.Module):
    def __init__(self, args):
        super(get_model, self).__init__()
        channels = 64
        token_dim = channels
        patch_size = 1
        self.channels = channels
        self.angRes_in = args.angRes_in
        self.angRes_out = args.angRes_out
        self.task = args.task

        ##################### Initial Convolution #####################
        self.conv_init0 = nn.Sequential(
            nn.Conv3d(3, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), dilation=1, bias=False),
        )
        self.conv_init = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), dilation=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), dilation=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), dilation=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

        ################ Alternate AngTrans & SpaTrans ################
        self.altblock = nn.Sequential(
            AltFilter(channels, token_dim, patch_size),
            AltFilter(channels, token_dim, patch_size),
            AltFilter(channels, token_dim, patch_size),
            AltFilter(channels, token_dim, patch_size),
            AltFilter(channels, token_dim, patch_size),
        )

        ####################### UP Sampling ###########################
        outputpadding = 1 if self.angRes_out%2 == 0 else 0
        self.upsampling = nn.Sequential(
            Rearrange('b c u v h w -> (b u) c v h w'),
            nn.ConvTranspose3d(channels, channels, kernel_size=(5, 1, 3), padding=(0, 0, 1),
                               stride=((self.angRes_out - 5 - outputpadding) // (self.angRes_in - 1), 1, 1),
                               output_padding=(outputpadding, 0, 0)),
            Rearrange('(b u) c v h w -> (b v) c u h w', u=self.angRes_in),
            nn.ConvTranspose3d(channels, channels, kernel_size=(5, 3, 1), padding=(0, 1, 0),
                               stride=((self.angRes_out - 5 - outputpadding) // (self.angRes_in - 1), 1, 1),
                               output_padding=(outputpadding, 0, 0)),
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, 3, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            Rearrange('(b v) c u h w -> b c u v h w', v=self.angRes_out),
        )

    def forward(self, lr, info=None):
        [b, c, u, v, h, w] = lr.size()

        # Initial Convolution
        buffer = rearrange(lr, 'b c u v h w -> b c (u v) h w')
        buffer = self.conv_init0(buffer)
        buffer = self.conv_init(buffer) + buffer  # [B, C, A^2, h, w]

        # Deep Spatial-Angular Correlation Learning
        buffer = rearrange(buffer, 'b c (u v) h w -> b c u v h w', u=u, v=v)
        buffer = self.altblock(buffer) + buffer

        # Up-Sampling
        sr = self.upsampling(buffer)

        out = {}
        out['SR'] = sr
        return out


class BasicTrans(nn.Module):
    def __init__(self, channels, token_dim, num_heads=8, dropout=0.):
        super(BasicTrans, self).__init__()
        self.linear_in = nn.Linear(channels, token_dim, bias=False)
        self.norm = nn.LayerNorm(token_dim)
        self.num_heads = num_heads

        self.qk_ff = nn.Linear(token_dim, 2*token_dim, bias=False)
        self.v_ff = nn.Linear(token_dim, token_dim, bias=False)
        self.out_ff = nn.Linear(token_dim, token_dim, bias=False)
        self.softmax = nn.Softmax(dim=2)
        self.dropout = nn.Dropout(dropout)

        self.feed_forward = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim * 2, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim, bias=False),
            nn.Dropout(dropout)
        )
        self.linear_out = nn.Linear(token_dim, channels, bias=False)

    def forward(self, epi_token):
        epi_token = self.linear_in(epi_token)

        # generate query and key
        epi_token_norm = self.norm(epi_token)
        qk = self.qk_ff(epi_token_norm)
        qk = rearrange(qk, 'tgt_len B (Nh c) -> (B Nh) tgt_len c', Nh=self.num_heads)
        qk = qk / math.sqrt(qk.size(2) // 2)
        [query, key] = torch.chunk(qk, 2, dim=2)

        # generate value
        v = self.v_ff(epi_token)
        v = rearrange(v, 'tgt_len B (Nh c) -> (B Nh) tgt_len c', Nh=self.num_heads)
        value = v / math.sqrt(v.size(2))

        # query x key -> attention map, (B, Nt, E) x (B, Ns, E) -> (B, Nt, Ns)
        attn = torch.einsum('b t c, b s c -> b t s', query, key)
        attn = self.dropout(self.softmax(attn))
        attn_output_weights = rearrange(attn, '(B Nh) Nt Ns -> B Nh Nt Ns', Nh=self.num_heads).mean(dim=1)

        # atten x value -> output, (B, Nt, Ns) x (B, Ns, E) -> (B, Nt, E)
        output = torch.einsum('b t s, b s c -> b t c', attn, value)
        output = rearrange(output, '(B Nh) tgt_len c -> tgt_len B (Nh c)', Nh=self.num_heads)
        epi_token = self.out_ff(output) + epi_token

        # feed forward
        epi_token = self.feed_forward(epi_token) + epi_token
        epi_token = self.linear_out(epi_token)

        return epi_token, attn_output_weights


class AltFilter(nn.Module):
    def __init__(self, channels, token_dim, patch_size):
        super(AltFilter, self).__init__()
        self.p = patch_size
        self.epi_trans = BasicTrans(channels*patch_size**2, token_dim)
        self.conv = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=(3, 3, 1), padding=(1, 1, 0), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, buffer):
        shortcut = buffer
        [b, _, u, v, h, w] = buffer.size()

        # Horizontal
        buffer = rearrange(buffer, 'b c u v (h c_h) (w c_w) -> (u h) (b v w) (c c_h c_w)', c_h=self.p, c_w=self.p)
        [buffer, _] = self.epi_trans(buffer)
        buffer = rearrange(buffer, '(u h) (b v w) (c c_h c_w) -> (b v) c u (h c_h) (w c_w)', b=b, u=u, v=v, c_h=self.p, c_w=self.p)
        buffer = self.conv(buffer)
        buffer = rearrange(buffer, '(b v) c u h w -> b c u v h w', u=u, v=v)
        buffer = buffer + shortcut

        # Vertical
        buffer = rearrange(buffer, 'b c u v (h c_h) (w c_w) -> (v w) (b u h) (c c_h c_w)', c_h=self.p, c_w=self.p)
        [buffer, _] = self.epi_trans(buffer)
        buffer = rearrange(buffer, '(v w) (b u h) (c c_h c_w) -> (b u) c v (w c_w) (h c_h)', b=b, u=u, v=v, c_h=self.p, c_w=self.p)
        buffer = self.conv(buffer)
        buffer = rearrange(buffer, '(b u) c v w h -> b c u v h w', u=u, v=v)
        buffer = buffer + shortcut

        return buffer


class get_loss(nn.Module):
    def __init__(self, args):
        super(get_loss, self).__init__()
        self.criterion_Loss = torch.nn.L1Loss()

    def forward(self, SR, HR, info=None):
        loss = self.criterion_Loss(SR['SR'], HR)

        return loss


def weights_init(m):
    pass
