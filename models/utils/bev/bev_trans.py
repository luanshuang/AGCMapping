import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from models.utils.bev.NetVLAD import NetVLAD
def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
            self,
            inplanes: int,
            planes: int,
            stride: int = 1,
            downsample: bool = False,
            groups: int = 1,
            base_width: int = 64,
            dilation: int = 1,
    ) -> None:
        super(BasicBlock, self).__init__()
        norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride
        self.ds_layer = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(planes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample:
            identity = self.ds_layer(x)

        out += identity
        out = self.relu(out)

        return out
class ResidualBlock(nn.Module):
    """单个残差块"""
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)
        return out


class PyramidCNN(nn.Module):
    """残差金字塔卷积，添加多尺度特征聚合"""

    def __init__(self, input_channels=1, base_channels=32, fusion_method='concat'):
        """
        :param input_channels: 输入图像的通道数
        :param base_channels: 基础通道数
        :param fusion_method: 特征融合方法，可选 'concat' 或 'sum'
        """
        super(PyramidCNN, self).__init__()
        self.fusion_method = fusion_method

        # 初始卷积层
        self.layer1 = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )

        # 多层残差块
        self.layer2 = self._make_layer(base_channels, base_channels, num_blocks=2, stride=1)
        self.layer3 = self._make_layer(base_channels, base_channels * 2, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(base_channels * 2, base_channels * 4, num_blocks=2, stride=2)

        # 融合后通道数
        fusion_channels = {
            'concat': base_channels + base_channels * 2 + base_channels * 4,
            'sum': base_channels * 4
        }[fusion_method]

        # 融合后的特征投影
        self.feature_projection = nn.Conv2d(fusion_channels, base_channels * 4, kernel_size=1, stride=1)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        """构建残差块"""
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = [ResidualBlock(in_channels, out_channels, stride, downsample)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 多尺度特征提取
        f1 = self.layer1(x)  # Shape: [B, base_channels, H, W]
        f2 = self.layer2(f1)  # Shape: [B, base_channels, H, W]
        f3 = self.layer3(f2)  # Shape: [B, base_channels * 2, H/2, W/2]
        f4 = self.layer4(f3)  # Shape: [B, base_channels * 4, H/4, W/4]

        # 特征聚合
        if self.fusion_method == 'concat':
            # 插值上采样到最高分辨率，然后拼接
            f3_upsampled = nn.functional.interpolate(f3, size=f1.shape[2:], mode='bilinear', align_corners=False)
            f4_upsampled = nn.functional.interpolate(f4, size=f1.shape[2:], mode='bilinear', align_corners=False)
            fused_features = torch.cat([f1, f3_upsampled, f4_upsampled], dim=1)
        elif self.fusion_method == 'sum':
            # 上采样并求和
            f3_upsampled = nn.functional.interpolate(f3, size=f1.shape[2:], mode='bilinear', align_corners=False)
            f4_upsampled = nn.functional.interpolate(f4, size=f1.shape[2:], mode='bilinear', align_corners=False)
            fused_features = f1 + f3_upsampled + f4_upsampled
        else:
            raise ValueError("Unsupported fusion method. Choose 'concat' or 'sum'.")

        # 特征投影到统一的通道数
        fused_features = self.feature_projection(fused_features)

        return fused_features

class TransformerFeatureExtractor(nn.Module):
    def __init__(self, feature_dim=32, img_size=(128, 128), patch_size=16, num_heads=8, embed_dim=64, num_layers=6):
        super(TransformerFeatureExtractor, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embedding = nn.Conv2d(
            in_channels=feature_dim,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Positional encoding
        num_patches = ((img_size[0] + patch_size - 1) // patch_size) * ((img_size[1] + patch_size - 1) // patch_size)
        self.positional_encoding = nn.Parameter(torch.zeros(1, num_patches, embed_dim))

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Projection back to image feature space
        self.feature_projection = nn.Conv2d(
            in_channels=embed_dim,
            out_channels=feature_dim,
            kernel_size=1
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # Pad to match patch size
        pad_h = (math.ceil(H / self.patch_size) * self.patch_size - H)
        pad_w = (math.ceil(W / self.patch_size) * self.patch_size - W)
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=0)

        # Patch embedding
        patches = self.patch_embedding(x)  # [B, embed_dim, H/patch_size, W/patch_size]
        B, embed_dim, H_out, W_out = patches.shape

        # Flatten and add positional encoding
        patches = patches.flatten(2).permute(0, 2, 1)  # [B, num_patches, embed_dim]
        patches += self.positional_encoding[:, :patches.size(1), :]

        # Transformer encoding
        encoded_patches = self.transformer_encoder(patches)

        # Reshape back to grid
        encoded_patches = encoded_patches.permute(0, 2, 1).reshape(B, embed_dim, H_out, W_out)

        # Projection back to feature space
        features = self.feature_projection(encoded_patches)

        # Crop to original size
        features = features[:, :, :H, :W]
        return features

class PyramidTransformer(nn.Module):
    def __init__(self, input_channels=1, output_channels=32, img_size=(128, 128), patch_size=16, num_heads=8, embed_dim=64, num_layers=6):
        super(PyramidTransformer, self).__init__()
        self.img_size = img_size
        self.embedding_feature = 32
        # cnn backbone
        self.encoder = nn.Sequential(
            BasicBlock(1, 16, downsample=True),
            BasicBlock(16, 16, downsample=False),
            BasicBlock(16, 16, downsample=False),
            BasicBlock(16, self.embedding_feature, downsample=True),
            BasicBlock(self.embedding_feature, self.embedding_feature, downsample=False),
            BasicBlock(self.embedding_feature, self.embedding_feature, downsample=False),
        )
        # self.pyramid_cnn = PyramidCNN(input_channels, base_channels=int(output_channels / 4))
        self.transformer = TransformerFeatureExtractor(
            feature_dim=output_channels,
            img_size=img_size,
            patch_size=patch_size,
            num_heads=num_heads,
            embed_dim=embed_dim,
            num_layers=num_layers
        )
        # self.score_fn = nn.Sequential(
        #     nn.Linear(self.embedding_feature, self.embedding_feature, bias=False),
        #     nn.Softmax(dim=0)
        # )
        self.pool = NetVLAD()

    def forward(self, x):
        x = x.unsqueeze(-1)
        B, bevs_num, H, W, _ = x.shape
        x = x.reshape(-1, H, W, 1).permute(0, 3, 1, 2)  # B * bevs_num, channels, H, W
        assert (H, W) == self.img_size, f"Expected input size (H, W) = {self.img_size}, but got (H, W) = ({H}, {W})."
        x = self.encoder(x)  # cnn backbone feature   B * bevs_num, out_channels, H, W
        # x = self.pyramid_cnn(x)  # 特征提取
        x = self.transformer(x)  # Transformer 编码 B * bevs_num, out_channels, H/4, W/4
        # x = self.score_fn(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) * x
        x = self.pool(x)  # NetVLAD  B * bevs_num, embedding
        x = x.reshape(B, bevs_num, -1)
        out = torch.sum(x, dim=1, keepdim=True).squeeze(1)
        return x, out
