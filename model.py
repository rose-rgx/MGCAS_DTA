

"""
MGCAS + SE Channel Attention in each StackCNN branch
Protein branch:
Embedding -> Multi-scale StackCNN
Each StackCNN:
    Conv stack -> SE channel attention -> AdaptiveMaxPool1d(1)
Then:
    ScaleAttention over branch vectors -> Linear
"""


class Conv1dReLU(nn.Module):
    """
    Example:
        kernel_size=3, stride=1, padding=1
        kernel_size=5, stride=1, padding=2
        kernel_size=7, stride=1, padding=3
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.inc = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding
            ),
            nn.ReLU()
        )

    def forward(self, x):
        return self.inc(x)


class LinearReLU(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.inc = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=out_features, bias=bias),
            nn.ReLU()
        )

    def forward(self, x):
        return self.inc(x)


class SEChannelAttention1D(nn.Module):
    """
    1D SE channel attention for feature map [B, C, L]
    Squeeze: global average pooling over length dimension
    Excitation: FC -> ReLU -> FC -> Sigmoid
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(4, channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(channels, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, channels, bias=True)
        self.act = nn.ReLU()
        self.gate = nn.Sigmoid()

        # 保存最近一次通道权重，便于可视化
        self.last_channel_attn = None

    def forward(self, x):
        # x: [B, C, L]
        b, c, _ = x.size()

        s = self.avg_pool(x).view(b, c)          # [B, C]
        s = self.fc1(s)                          # [B, hidden]
        s = self.act(s)
        s = self.fc2(s)                          # [B, C]
        s = self.gate(s).view(b, c, 1)          # [B, C, 1]

        self.last_channel_attn = s.squeeze(-1)  # [B, C]

        out = x * s
        return out


class StackCNN(nn.Module):
    """
    A branch with:
        stacked Conv1d+ReLU -> SE channel attention -> AdaptiveMaxPool1d(1)
    """
    def __init__(self, layer_num, in_channels, out_channels, kernel_size, stride=1, padding=0, se_reduction=16):
        super().__init__()

        conv_layers = OrderedDict()
        conv_layers['conv_layer0'] = Conv1dReLU(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding
        )
        for layer_idx in range(layer_num - 1):
            conv_layers[f'conv_layer{layer_idx + 1}'] = Conv1dReLU(
                out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding
            )

        self.conv_stack = nn.Sequential(conv_layers)
        self.se = SEChannelAttention1D(out_channels, reduction=se_reduction)
        self.pool = nn.AdaptiveMaxPool1d(1)

        # 保存最近一次 SE 权重，便于分析
        self.last_channel_attn = None

    def forward(self, x):
        # x: [B, C_in, L]
        x = self.conv_stack(x)           # [B, C_out, L]
        x = self.se(x)                   # [B, C_out, L]
        self.last_channel_attn = self.se.last_channel_attn  # [B, C_out]
        x = self.pool(x).squeeze(-1)     # [B, C_out]
        return x


class ScaleAttention(nn.Module):
    """
    对多个尺度特征做注意力加权融合
    输入:
        feat_list: list of [B, C]
    输出:
        fused: [B, C]
        attn_weights: [B, S]
    """
    def __init__(self, feat_dim, hidden_dim=None, dropout=0.1):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = feat_dim // 2

        self.score_net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, feat_list):
        # feat_list: list of S tensors, each [B, C]
        x = torch.stack(feat_list, dim=1)            # [B, S, C]
        scores = self.score_net(x)                   # [B, S, 1]
        attn_weights = torch.softmax(scores, dim=1)  # [B, S, 1]
        fused = (x * attn_weights).sum(dim=1)        # [B, C]
        return fused, attn_weights.squeeze(-1)       # [B, C], [B, S]


class TargetRepresentation(nn.Module):
    """
    Protein encoder:
        Embedding -> multi-scale StackCNN branches
        each branch: conv stack + SE + maxpool
        then scale attention fusion
    """
    def __init__(self, block_num, vocab_size, embedding_num):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embedding_num, padding_idx=0)

        self.block_list = nn.ModuleList()
        for block_idx in range(block_num):
            self.block_list.append(
                StackCNN(
                    layer_num=block_idx + 1,
                    in_channels=embedding_num,
                    out_channels=96,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    se_reduction=16
                )
            )

        self.scale_attention = ScaleAttention(feat_dim=96, hidden_dim=48, dropout=0.1)
        self.linear = nn.Linear(96, 96)

        # 保存最近一次多尺度权重
        self.last_scale_attn = None
        # 保存最近一次各分支 SE 通道权重
        self.last_branch_channel_attn = None

    def forward(self, x):
        # x: [B, L]
        x = self.embed(x).permute(0, 2, 1)   # [B, E, L]

        feats = []
        branch_channel_attn = []

        for block in self.block_list:
            feat = block(x)                                  # [B, 96]
            feats.append(feat)
            branch_channel_attn.append(block.last_channel_attn)  # each [B, 96]

        x, attn_weights = self.scale_attention(feats)        # [B, 96], [B, S]

        self.last_scale_attn = attn_weights
        self.last_branch_channel_attn = branch_channel_attn

        x = self.linear(x)
        return x


class NodeLevelBatchNorm(_BatchNorm):
    r"""
    Applies Batch Normalization over a batch of graph data.
    Shape:
        - Input: [batch_nodes_dim, node_feature_dim]
        - Output: [batch_nodes_dim, node_feature_dim]
    batch_nodes_dim: all nodes of a batch graph
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super(NodeLevelBatchNorm, self).__init__(
            num_features, eps, momentum, affine, track_running_stats
        )

    def _check_input_dim(self, input):
        if input.dim() != 2:
            raise ValueError(f'expected 2D input (got {input.dim()}D input)')

    def forward(self, input):
        self._check_input_dim(input)

        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked = self.num_batches_tracked + 1
                if self.momentum is None:
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:
                    exponential_average_factor = self.momentum

        return F.batch_norm(
            input,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            self.training or not self.track_running_stats,
            exponential_average_factor,
            self.eps
        )

    def extra_repr(self):
        return 'num_features={num_features}, eps={eps}, affine={affine}'.format(**self.__dict__)


class GraphConvBn(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = gnn.GraphConv(in_channels, out_channels)
        self.norm = NodeLevelBatchNorm(out_channels)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        data.x = F.relu(self.norm(self.conv(x, edge_index)))
        return data


class DenseLayer(nn.Module):
    def __init__(self, num_input_features, growth_rate=32, bn_size=4):
        super().__init__()
        self.conv1 = GraphConvBn(num_input_features, int(growth_rate * bn_size))
        self.conv2 = GraphConvBn(int(growth_rate * bn_size), growth_rate)

    def bn_function(self, data):
        concated_features = torch.cat(data.x, 1)
        data.x = concated_features
        data = self.conv1(data)
        return data

    def forward(self, data):
        if isinstance(data.x, Tensor):
            data.x = [data.x]

        data = self.bn_function(data)
        data = self.conv2(data)
        return data


class DenseBlock(nn.ModuleDict):
    def __init__(self, num_layers, num_input_features, growth_rate=32, bn_size=4):
        super().__init__()
        for i in range(num_layers):
            layer = DenseLayer(num_input_features + i * growth_rate, growth_rate, bn_size)
            self.add_module(f'layer{i + 1}', layer)

    def forward(self, data):
        features = [data.x]
        for _, layer in self.items():
            data = layer(data)
            features.append(data.x)
            data.x = features

        data.x = torch.cat(data.x, 1)
        return data


class GraphDenseNet(nn.Module):
    def __init__(self, num_input_features, out_dim, growth_rate=32, block_config=(3, 3, 3, 3), bn_sizes=[2, 3, 4, 4]):
        super().__init__()
        self.features = nn.Sequential(OrderedDict([
            ('conv0', GraphConvBn(num_input_features, 32))
        ]))
        num_input_features = 32

        for i, num_layers in enumerate(block_config):
            block = DenseBlock(
                num_layers, num_input_features, growth_rate=growth_rate, bn_size=bn_sizes[i]
            )
            self.features.add_module(f'block{i + 1}', block)
            num_input_features += int(num_layers * growth_rate)

            trans = GraphConvBn(num_input_features, num_input_features // 2)
            self.features.add_module(f'transition{i + 1}', trans)
            num_input_features = num_input_features // 2

        self.classifer = nn.Linear(num_input_features, out_dim)

    def forward(self, data):
        data = self.features(data)
        x = gnn.global_mean_pool(data.x, data.batch)
        x = self.classifer(x)
        return x


class MGCAS(nn.Module):
    def __init__(self, block_num, vocab_protein_size, embedding_size=128, filter_num=32, out_dim=1):
        super().__init__()
        self.protein_encoder = TargetRepresentation(
            block_num=block_num,
            vocab_size=vocab_protein_size,
            embedding_num=embedding_size
        )

        self.ligand_encoder = GraphDenseNet(
            num_input_features=22,
            out_dim=filter_num * 3,
            block_config=[8, 8, 8],
            bn_sizes=[2, 2, 2]
        )

        self.classifier = nn.Sequential(
            nn.Linear(filter_num * 3 * 2, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, out_dim)
        )

    def forward(self, data):
        target = data.target
        protein_x = self.protein_encoder(target)
        ligand_x = self.ligand_encoder(data)

        x = torch.cat([protein_x, ligand_x], dim=-1)
        x = self.classifier(x)

        return x
