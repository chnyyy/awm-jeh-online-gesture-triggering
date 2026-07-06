import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CausalConv1d(nn.Module):
    """
    Causal 1D convolution: only looks at past and current frames.
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, stride=1):
        super(CausalConv1d, self).__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=self.padding,
            dilation=dilation
        )

    def forward(self, x):
        # x: (B, C, T)
        x = self.conv(x)
        if self.padding > 0:
            x = x[:, :, :-self.padding]  # Remove future frames
        return x


class ResidualBlock(nn.Module):
    """
    Residual block with causal convolution.
    """
    def __init__(self, channels, kernel_size, dilation, dropout=0.2):
        super(ResidualBlock, self).__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + residual
        out = self.relu(out)
        return out


class CausalTCN(nn.Module):
    """
    Causal Temporal Convolutional Network.
    Uses dilated causal convolutions to capture long-range dependencies.
    """
    def __init__(self, input_dim, channels=[512, 512, 512, 512], kernel_size=3, dropout=0.2):
        super(CausalTCN, self).__init__()
        self.input_proj = nn.Conv1d(input_dim, channels[0], kernel_size=1)

        layers = []
        num_levels = len(channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = channels[i]
            out_ch = channels[i]
            layers.append(ResidualBlock(in_ch, kernel_size, dilation, dropout))

        self.network = nn.Sequential(*layers)
        self.output_dim = channels[-1]

    def forward(self, x):
        """
        Args:
            x: (B, T, C) - batch, time, channels
        Returns:
            out: (B, T, C) - encoded features
        """
        # Transpose to (B, C, T) for conv1d
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        x = self.network(x)
        # Transpose back to (B, T, C)
        x = x.transpose(1, 2)
        return x


class CausalGRU(nn.Module):
    """
    Causal GRU encoder.
    """
    def __init__(self, input_dim, hidden_dim=512, num_layers=2, dropout=0.2):
        super(CausalGRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.output_dim = hidden_dim

    def forward(self, x):
        """
        Args:
            x: (B, T, C)
        Returns:
            out: (B, T, hidden_dim)
        """
        out, _ = self.gru(x)
        return out


class CausalLSTM(nn.Module):
    """
    Causal LSTM encoder.
    """
    def __init__(self, input_dim, hidden_dim=512, num_layers=2, dropout=0.2):
        super(CausalLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.output_dim = hidden_dim

    def forward(self, x):
        """
        Args:
            x: (B, T, C)
        Returns:
            out: (B, T, hidden_dim)
        """
        out, _ = self.lstm(x)
        return out


class CausalTransformer(nn.Module):
    """
    Causal Transformer encoder with masked self-attention.
    """
    def __init__(self, input_dim, d_model=512, nhead=8, num_layers=4, dropout=0.2):
        super(CausalTransformer, self).__init__()
        self.d_model = d_model

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_dim = d_model

    def generate_causal_mask(self, sz):
        """Generate causal mask to prevent attending to future tokens."""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask

    def forward(self, x):
        """
        Args:
            x: (B, T, C)
        Returns:
            out: (B, T, d_model)
        """
        B, T, C = x.shape

        x = self.input_proj(x)
        x = self.pos_encoder(x)

        # Create causal mask
        mask = self.generate_causal_mask(T).to(x.device)

        out = self.transformer(x, mask=mask, is_causal=True)
        return out


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer.
    """
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
