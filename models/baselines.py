import torch
import torch.nn as nn

from .feature_extractor import FeatureExtractor
from .heads import ClassificationHead
from .temporal_encoder import CausalGRU, CausalLSTM, CausalTCN, CausalTransformer


def build_temporal_encoder(config, input_dim):
    encoder_type = config['model']['temporal_encoder']
    channels = config['model']['tcn_channels']
    dropout = config['model']['tcn_dropout']

    if encoder_type == 'causal_tcn':
        return CausalTCN(
            input_dim=input_dim,
            channels=channels,
            kernel_size=config['model']['tcn_kernel_size'],
            dropout=dropout
        )
    if encoder_type == 'gru':
        return CausalGRU(
            input_dim=input_dim,
            hidden_dim=channels[0],
            num_layers=len(channels),
            dropout=dropout
        )
    if encoder_type == 'lstm':
        return CausalLSTM(
            input_dim=input_dim,
            hidden_dim=channels[0],
            num_layers=len(channels),
            dropout=dropout
        )
    if encoder_type == 'causal_transformer':
        return CausalTransformer(
            input_dim=input_dim,
            d_model=channels[0],
            nhead=config['model'].get('transformer_heads', 8),
            num_layers=len(channels),
            dropout=dropout
        )
    raise ValueError(f"Unsupported temporal encoder: {encoder_type}")


class TemporalClassifierBaseline(nn.Module):
    """
    Offline recognizer adapted to prefixes.

    This baseline uses the same feature extractor and causal temporal encoder
    as the AWM-JEH encoder, but only predicts gesture classes. Auxiliary outputs are
    neutral placeholders so the common evaluation code can be reused.
    """

    def __init__(self, config):
        super().__init__()
        self.num_classes = config['model']['num_classes']
        self.feature_dim = config['model']['feature_dim']
        self.input_channels = config['model'].get('input_channels', 3)

        self.feature_extractor = FeatureExtractor(
            backbone=config['model']['feature_extractor'],
            pretrained=True,
            feature_dim=self.feature_dim,
            input_channels=self.input_channels
        )
        self.temporal_encoder = build_temporal_encoder(config, self.feature_dim)
        self.classification_head = ClassificationHead(
            self.temporal_encoder.output_dim,
            self.num_classes
        )

    def forward(self, x, extract_features=True):
        if extract_features:
            features = self.feature_extractor(x)
        else:
            features = x

        temporal_features = self.temporal_encoder(features)
        class_logits = self.classification_head(temporal_features)

        B, T, C = class_logits.shape
        device = class_logits.device

        activation = torch.ones(B, T, 1, device=device)
        progress = torch.zeros(B, T, 1, device=device)
        trigger = torch.zeros(B, T, 1, device=device)
        evidence = torch.softmax(class_logits, dim=-1)

        return {
            'activation': activation,
            'class_logits': class_logits,
            'progress': progress,
            'trigger': trigger,
            'accumulated_logits': class_logits,
            'evidence': evidence,
            'temporal_features': temporal_features
        }
