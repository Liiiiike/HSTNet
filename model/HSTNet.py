import math
import ml_collections
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE_VERSION = "hstnet-paper-v2"


def get_CTranS_config():
    config = ml_collections.ConfigDict()
    config.KV_size = 480
    config.transformer = ml_collections.ConfigDict()
    config.transformer.num_heads = 1
    config.transformer.num_layers = 4
    config.patch_sizes = [16, 8, 4, 2]
    config.base_channel = 32
    config.n_classes = 1
    return config


class Channel_Embeddings(nn.Module):
    def __init__(self, channels, patch):
        super().__init__()
        self.patch_embeddings = nn.Conv2d(channels, channels, patch, stride=patch)

    def forward(self, x):
        return self.patch_embeddings(x)


class Reconstruct(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1)
        self.norm = nn.BatchNorm2d(channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x, size):
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.activation(self.norm(self.conv(x)))


class AttentionLayer(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.channels = channels
        self.psi = nn.InstanceNorm2d(heads)

    def forward(self, q, k, v):
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.channels)
        return self.psi(scores).softmax(dim=-1) @ v


class Attention_org(nn.Module):
    """Depthwise queries, concatenated keys/values, and dilated attention."""
    def __init__(self, config, channel_num):
        super().__init__()
        self.num_attention_heads = config.transformer.num_heads
        self.KV_size = sum(channel_num)
        self.dilation_rate = (1, 2, 4, 8)
        if any(channels % self.num_attention_heads for channels in channel_num):
            raise ValueError("Branch channels must be divisible by num_heads")
        for i, channels in enumerate(channel_num, 1):
            setattr(self, f"mhead{i}", nn.Conv2d(channels, channels, 1, bias=False))
            setattr(self, f"q{i}", nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False))
            setattr(self, f"project_out{i}", nn.Conv2d(channels, channels, 1, bias=False))
        self.attn_layer = AttentionLayer(self.KV_size, self.num_attention_heads)

    def forward(self, *embeddings):
        batch, _, height, width = embeddings[0].shape
        queries = []
        for i, embedding in enumerate(embeddings, 1):
            query = getattr(self, f"q{i}")(getattr(self, f"mhead{i}")(embedding))
            queries.append(query.reshape(batch, self.num_attention_heads, -1, height * width))
        key = value = torch.cat(queries, dim=2)
        outputs = []
        for i, (query, dilation) in enumerate(zip(queries, self.dilation_rate), 1):
            attended = self.attn_layer(query[..., ::dilation], key[..., ::dilation], value[..., ::dilation])
            restored = query.clone()
            restored[..., ::dilation] = attended
            restored = restored.reshape(batch, -1, height, width)
            outputs.append(getattr(self, f"project_out{i}")(restored))
        return tuple(outputs)


class LayerNorm3d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class Block_ViT(nn.Module):
    def __init__(self, config, channel_num):
        super().__init__()
        self.norms = nn.ModuleList(LayerNorm3d(channels) for channels in channel_num)
        self.channel_attn = Attention_org(config, channel_num)

    def forward(self, *features):
        normalized = [norm(feature) for norm, feature in zip(self.norms, features)]
        updates = self.channel_attn(*normalized)
        return tuple(feature + update for feature, update in zip(features, updates))


class Encoder(nn.Module):
    def __init__(self, config, channel_num):
        super().__init__()
        self.layer = nn.ModuleList(Block_ViT(config, channel_num) for _ in range(config.transformer.num_layers))
        self.norms = nn.ModuleList(LayerNorm3d(channels) for channels in channel_num)

    def forward(self, *features):
        for block in self.layer:
            features = block(*features)
        return tuple(norm(feature) for norm, feature in zip(self.norms, features))


class ChannelTransformer(nn.Module):
    def __init__(self, config, channel_num):
        super().__init__()
        self.embeddings = nn.ModuleList(Channel_Embeddings(channels, patch)
                                       for channels, patch in zip(channel_num, config.patch_sizes))
        self.encoder = Encoder(config, channel_num)
        self.reconstruct = nn.ModuleList(Reconstruct(channels) for channels in channel_num)

    def forward(self, *features):
        embedded = [embedding(feature) for embedding, feature in zip(self.embeddings, features)]
        encoded = self.encoder(*embedded)
        return tuple(feature + reconstruct(value, feature.shape[-2:])
                     for feature, value, reconstruct in zip(features, encoded, self.reconstruct))


class EdgeEnhancer(nn.Module):
    def __init__(self, channels, kernel_size):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size, stride=1, padding=kernel_size // 2, count_include_pad=False)
        self.out_conv = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        return x + self.out_conv(x - self.pool(x))


class MEEM(nn.Module):
    def __init__(self, in_dim, kernel_size):
        super().__init__()
        hidden = in_dim // 2
        self.in_conv = nn.Conv2d(in_dim, hidden, 1, bias=False)
        self.pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.edge_enhance = nn.ModuleList(EdgeEnhancer(hidden, kernel_size) for _ in range(3))
        self.out_conv = nn.Conv2d(hidden * 4, in_dim, 1, bias=False)

    def forward(self, x):
        feature = self.in_conv(x)
        scales = [feature]
        for enhance in self.edge_enhance:
            feature = self.pool(feature)
            scales.append(enhance(feature))
        return self.out_conv(torch.cat(scales, dim=1))


class CBL(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class CCA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mlp_x = nn.Linear(channels, channels)
        self.mlp_g = nn.Linear(channels, channels)

    def forward(self, g, x):
        gate = (self.mlp_x(x.mean((2, 3))) + self.mlp_g(g.mean((2, 3)))) / 2
        return F.relu(x * gate.sigmoid()[:, :, None, None])


class UpBlock_attention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.coatt = CCA(in_channels // 2)
        self.nConvs = nn.Sequential(CBL(in_channels, out_channels), CBL(out_channels, out_channels))

    def forward(self, x, skip):
        up = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.nConvs(torch.cat([self.coatt(up, skip), up], dim=1))


class Res_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(0.01, inplace=True)
        self.shortcut = (nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels))
                         if in_channels != out_channels else nn.Identity())

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class HSTNet(nn.Module):
    architecture_version = ARCHITECTURE_VERSION

    def __init__(self, config=None, n_channels=3, n_classes=1, img_size=256, vis=False, deepsuper=True):
        super().__init__()
        config = get_CTranS_config() if config is None else config
        if n_classes != 1:
            raise ValueError("HSTNet uses binary target segmentation")
        self.deepsuper = deepsuper
        channels = config.base_channel
        self.pool = nn.MaxPool2d(2)
        self.inc = Res_block(n_channels, channels)
        self.down_encoder1 = Res_block(channels, channels * 2)
        self.down_encoder2 = Res_block(channels * 2, channels * 4)
        self.down_encoder3 = Res_block(channels * 4, channels * 8)
        self.down_encoder4 = Res_block(channels * 8, channels * 8)
        self.mtc = ChannelTransformer(config, [channels, channels * 2, channels * 4, channels * 8])
        for i, kernel in enumerate((13, 11, 9, 7)):
            setattr(self, f"mda{i+1}", MEEM(channels * 2 ** i, kernel))
        self.up_decoder4 = UpBlock_attention(channels * 16, channels * 4)
        self.up_decoder3 = UpBlock_attention(channels * 8, channels * 2)
        self.up_decoder2 = UpBlock_attention(channels * 4, channels)
        self.up_decoder1 = UpBlock_attention(channels * 2, channels)
        self.outc = nn.Conv2d(channels, 1, 1)
        if deepsuper:
            self.gt_conv5 = nn.Conv2d(channels * 8, 1, 1)
            self.gt_conv4 = nn.Conv2d(channels * 4, 1, 1)
            self.gt_conv3 = nn.Conv2d(channels * 2, 1, 1)
            self.gt_conv2 = nn.Conv2d(channels, 1, 1)
            self.outconv = nn.Conv2d(5, 1, 1)

    def forward(self, x, warm_flag=True):
        if min(x.shape[-2:]) < 32 or any(size % 16 for size in x.shape[-2:]):
            raise ValueError("Input height and width must be multiples of 16 and at least 32")
        e1 = self.inc(x)
        e2 = self.down_encoder1(self.pool(e1))
        e3 = self.down_encoder2(self.pool(e2))
        e4 = self.down_encoder3(self.pool(e3))
        d5 = self.down_encoder4(self.pool(e4))
        encoder = (e1, e2, e3, e4)
        transformed = self.mtc(*encoder)
        skips = [global_feature + getattr(self, f"mda{i+1}")(feature)
                 for i, (feature, global_feature) in enumerate(zip(encoder, transformed))]
        d4 = self.up_decoder4(d5, skips[3])
        d3 = self.up_decoder3(d4, skips[2])
        d2 = self.up_decoder2(d3, skips[1])
        primary = self.outc(self.up_decoder1(d2, skips[0])).sigmoid()
        if not self.deepsuper or not warm_flag:
            return [], primary
        auxiliaries = [F.interpolate(head(feature).sigmoid(), size=primary.shape[-2:],
                                    mode="bilinear", align_corners=False)
                       for head, feature in zip((self.gt_conv5, self.gt_conv4, self.gt_conv3, self.gt_conv2),
                                                (d5, d4, d3, d2))]
        fused = self.outconv(torch.cat([*reversed(auxiliaries), primary], dim=1)).sigmoid()
        return [*auxiliaries, fused], primary
