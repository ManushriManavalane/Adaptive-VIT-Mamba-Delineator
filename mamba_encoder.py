import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    """Mamba selective state-space block with input-dependent Delta, B, and C."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, 1 + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(1, self.d_inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, inputs):
        residual = inputs
        x = self.norm(inputs)
        batch, length, _ = x.shape
        x, gate = self.in_proj(x).chunk(2, dim=-1)
        x = self.conv1d(x.transpose(1, 2))[..., :length].transpose(1, 2)
        x = F.silu(x)

        params = self.x_proj(x)
        delta = F.softplus(self.dt_proj(params[..., :1]))
        B = params[..., 1 : 1 + self.d_state]
        C = params[..., 1 + self.d_state :]
        A = -torch.exp(self.A_log).to(dtype=x.dtype, device=x.device)
        state = torch.zeros(batch, self.d_inner, self.d_state, dtype=x.dtype, device=x.device)
        outputs = []
        for step in range(length):
            dt = delta[:, step, :]
            dA = torch.exp(dt.unsqueeze(-1) * A)
            dB = dt.unsqueeze(-1) * B[:, step, :].unsqueeze(1)
            state = dA * state + dB * x[:, step, :].unsqueeze(-1)
            y = (state * C[:, step, :].unsqueeze(1)).sum(dim=-1) + self.D * x[:, step, :]
            outputs.append(y)

        y = torch.stack(outputs, dim=1) * F.silu(gate)
        return residual + self.out_proj(y)


class MambaEncoder(nn.Module):
    """Patchify XYZ input, run genuine selective SSM blocks, and return an embedding.

    Input: XYZ tensor (B, C, H, W)
    Output: embedding tensor (B, embed_dim)
    """

    def __init__(
        self,
        in_channels=3,
        patch_size=16,
        embed_dim=256,
        num_layers=4,
        num_heads=None,
        mlp_dim=None,
        d_state=16,
        d_conv=4,
        expand=2,
        image_size=224,
        use_cls_token=True,
        dropout=0.0,
    ):
        super().__init__()
        del num_heads, mlp_dim, dropout
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token
        self.image_size = image_size

        # projection from flattened patch to embedding dim
        patch_dim = in_channels * patch_size * patch_size
        self.patch_proj = nn.Linear(patch_dim, embed_dim)

        # optional cls token
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        else:
            self.register_parameter('cls_token', None)

        # positional embeddings (num_patches + cls)
        num_patches = (image_size // patch_size) ** 2
        self.num_patches = num_patches
        pe_len = num_patches + (1 if use_cls_token else 0)
        self.pos_embed = nn.Parameter(torch.zeros(1, pe_len, embed_dim))
        self.layers = nn.ModuleList([SelectiveSSM(embed_dim, d_state=d_state, d_conv=d_conv, expand=expand) for _ in range(num_layers)])

        self.norm = nn.LayerNorm(embed_dim)

        # final pooling/projection
        self.pool = nn.Identity()

        # init
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.xavier_uniform_(self.patch_proj.weight)
        if self.patch_proj.bias is not None:
            nn.init.zeros_(self.patch_proj.bias)

    def _pad_to_multiple(self, x, multiple):
        # x: (B,C,H,W) pad H and W to be divisible by multiple
        _, _, H, W = x.shape
        pad_h = (math.ceil(H / multiple) * multiple) - H
        pad_w = (math.ceil(W / multiple) * multiple) - W
        if pad_h == 0 and pad_w == 0:
            return x, (0, 0, 0, 0)
        # pad (left,right,top,bottom)
        pad = (0, pad_w, 0, pad_h)
        x = F.pad(x, pad)
        return x, pad

    def forward(self, x):
        """x: (B, C, H, W). Returns (B, embed_dim)."""
        B, C, H, W = x.shape

        # ensure input channels match
        if C != self.in_channels:
            raise ValueError(f'Expected in_channels={self.in_channels}, got {C}')

        # resize to image_size if input resolution differs
        if H != self.image_size or W != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode='bilinear', align_corners=False)
            _, _, H, W = x.shape

        # pad if needed so H,W divisible by patch_size
        x, pad = self._pad_to_multiple(x, self.patch_size)
        _, _, H2, W2 = x.shape

        ph = self.patch_size
        pw = self.patch_size

        # unfold into patches
        unfold = nn.Unfold(kernel_size=(ph, pw), stride=(ph, pw))
        patches = unfold(x)  # (B, C*ph*pw, N)
        patches = patches.transpose(1, 2)  # (B, N, patch_dim)

        # project patches
        tokens = self.patch_proj(patches)  # (B, N, embed_dim)

        # if image_size used for pos_embed length differs from actual patch count, adapt
        N = tokens.size(1)
        if N != self.num_patches:
            # if sizes differ (e.g., image larger/smaller), interpolate positional embeddings
            pos = self.pos_embed
            if pos.size(1) - (1 if self.use_cls_token else 0) != N:
                # resize positional grid
                cls_pe = None
                if self.use_cls_token:
                    cls_pe = pos[:, :1, :]
                    grid_pe = pos[:, 1:, :]
                else:
                    grid_pe = pos
                D = self.embed_dim
                s = int(math.sqrt(grid_pe.size(1)))
                grid_pe = grid_pe.reshape(1, s, s, D).permute(0, 3, 1, 2)
                new_s = int(math.sqrt(N))
                grid_pe = F.interpolate(grid_pe, size=(new_s, new_s), mode='bilinear', align_corners=False)
                grid_pe = grid_pe.permute(0, 2, 3, 1).reshape(1, new_s * new_s, D)
                if self.use_cls_token:
                    pos = torch.cat([cls_pe, grid_pe], dim=1)
                else:
                    pos = grid_pe
        else:
            pos = self.pos_embed

        # add cls token if present
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, 1+N, D)

        tokens = tokens + pos.to(tokens.dtype).to(tokens.device)

        for layer in self.layers:
            tokens = layer(tokens)

        # pool
        if self.use_cls_token:
            out = tokens[:, 0, :]
        else:
            out = tokens.mean(dim=1)

        out = self.norm(out)
        out = self.pool(out)

        return out
