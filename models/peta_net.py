import torch
import torch.nn as nn
from .feature_extractor import FeatureExtractor
from .baselines import build_temporal_encoder
from .heads import (
    ActivationHead,
    ClassificationHead,
    ProgressHead,
    TriggerHead,
    PhaseConditionedHazardHead,
    EvidenceAccumulator
)


class AWMJEHNet(nn.Module):
    """
    Causal visual-temporal model used by AWM-JEH.

    The class name is kept for checkpoint compatibility with earlier
    experiment files. The public method name is Accumulated-Evidence
    Window-Marginalized Joint Evidence Hazard (AWM-JEH).
    """

    def __init__(self, config):
        super(AWMJEHNet, self).__init__()

        self.config = config
        self.num_classes = config['model']['num_classes']
        self.feature_dim = config['model']['feature_dim']
        self.evidence_decay = config['model']['evidence_decay']
        self.use_activation = config['model'].get('use_activation', True)
        self.use_progress = config['model'].get('use_progress', True)
        self.use_trigger = config['model'].get('use_trigger', True)
        self.use_evidence = config['model'].get('use_evidence', True)
        self.use_competing_hazard = config['model'].get('use_competing_hazard', False)
        self.input_channels = config['model'].get('input_channels', 3)

        # Feature extractor
        self.feature_extractor = FeatureExtractor(
            backbone=config['model']['feature_extractor'],
            pretrained=True,
            feature_dim=self.feature_dim,
            input_channels=self.input_channels
        )

        # Causal temporal encoder
        self.temporal_encoder = build_temporal_encoder(config, self.feature_dim)

        encoder_dim = self.temporal_encoder.output_dim

        # Prediction heads
        self.activation_head = ActivationHead(encoder_dim)
        self.classification_head = ClassificationHead(encoder_dim, self.num_classes)
        self.progress_head = ProgressHead(
            encoder_dim,
            num_phases=config['model']['num_phases'],
            continuous=True
        )
        self.trigger_head = TriggerHead(encoder_dim)
        if self.use_competing_hazard:
            self.class_hazard_head = PhaseConditionedHazardHead(
                encoder_dim, self.num_classes
            )

        # Evidence accumulator
        self.evidence_accumulator = EvidenceAccumulator(
            self.num_classes,
            decay=self.evidence_decay,
            activation_gated_reset=config['model'].get('activation_gated_evidence_reset', False)
        )

    def forward(self, x, extract_features=True):
        """
        Forward pass.

        Args:
            x: Input video tensor
               - If extract_features=True: (B, T, C, H, W) for 2D or (B, C, T, H, W) for 3D
               - If extract_features=False: (B, T, feature_dim) pre-extracted features
            extract_features: Whether to extract features or use pre-extracted ones

        Returns:
            outputs: Dictionary containing:
                - activation: (B, T, 1)
                - class_logits: (B, T, num_classes)
                - progress: (B, T, 1)
                - trigger: (B, T, 1)
                - accumulated_logits: (B, T, num_classes)
                - evidence: (B, T, num_classes)
        """
        # Extract features
        if extract_features:
            features = self.feature_extractor(x)  # (B, T, feature_dim)
        else:
            features = x

        # Temporal encoding
        temporal_features = self.temporal_encoder(features)  # (B, T, encoder_dim)

        # Predictions from all heads
        B, T = temporal_features.shape[:2]
        device = temporal_features.device

        if self.use_activation:
            activation = self.activation_head(temporal_features)  # (B, T, 1)
        else:
            activation = torch.ones(B, T, 1, device=device)

        class_logits = self.classification_head(temporal_features)  # (B, T, num_classes)

        if self.use_progress:
            progress = self.progress_head(temporal_features)  # (B, T, 1)
        else:
            progress = torch.zeros(B, T, 1, device=device)

        if self.use_trigger:
            binary_trigger = self.trigger_head(temporal_features)  # (B, T, 1)
        else:
            binary_trigger = torch.ones(B, T, 1, device=device)

        class_hazard_logits = None
        if self.use_competing_hazard:
            class_hazard_logits = self.class_hazard_head(
                temporal_features, activation, progress
            )
            hazard_probs = torch.softmax(class_hazard_logits, dim=-1)
            trigger = 1.0 - hazard_probs[..., :1]
        else:
            trigger = binary_trigger

        # Evidence accumulation
        if self.use_evidence:
            accumulated_logits, evidence = self.evidence_accumulator(
                class_logits, activation, progress
            )
        else:
            accumulated_logits = class_logits
            evidence = torch.softmax(class_logits, dim=-1)

        outputs = {
            'activation': activation,
            'class_logits': class_logits,
            'progress': progress,
            'trigger': trigger,
            'binary_trigger': binary_trigger,
            'class_hazard_logits': class_hazard_logits,
            'accumulated_logits': accumulated_logits,
            'evidence': evidence,
            'temporal_features': temporal_features
        }

        return outputs

    def online_inference(self, frame_stream, thresholds, cooldown_frames=15):
        """
        Online inference on continuous video stream.

        Args:
            frame_stream: Iterator yielding frames
            thresholds: Dict with 'activation', 'trigger', 'confidence'
            cooldown_frames: Frames to wait after trigger before next detection

        Yields:
            detections: Dict with 'frame_idx', 'class', 'confidence', 'trigger_time'
        """
        self.eval()

        feature_buffer = []
        frame_idx = 0
        cooldown_counter = 0

        with torch.no_grad():
            for frame in frame_stream:
                # Extract feature for current frame
                if len(frame.shape) == 3:
                    frame = frame.unsqueeze(0).unsqueeze(0)  # (1, 1, C, H, W)

                feature = self.feature_extractor(frame)  # (1, 1, feature_dim)
                feature_buffer.append(feature)

                # Keep only recent history
                if len(feature_buffer) > 100:
                    feature_buffer = feature_buffer[-100:]

                # Stack features
                features = torch.cat(feature_buffer, dim=1)  # (1, T, feature_dim)

                # Forward pass
                outputs = self.forward(features, extract_features=False)

                # Get predictions for current frame (last time step)
                curr_activation = outputs['activation'][0, -1, 0].item()
                curr_trigger = outputs['trigger'][0, -1, 0].item()
                curr_logits = outputs['accumulated_logits'][0, -1, :]
                curr_probs = torch.softmax(curr_logits, dim=0)
                curr_class = torch.argmax(curr_probs).item()
                curr_confidence = curr_probs[curr_class].item()

                # Check cooldown
                if cooldown_counter > 0:
                    cooldown_counter -= 1
                    frame_idx += 1
                    continue

                # Trigger decision
                if (curr_activation > thresholds['activation'] and
                    curr_trigger > thresholds['trigger'] and
                    curr_confidence > thresholds['confidence']):

                    detection = {
                        'frame_idx': frame_idx,
                        'class': curr_class,
                        'confidence': curr_confidence,
                        'activation': curr_activation,
                        'trigger': curr_trigger
                    }

                    yield detection

                    # Set cooldown
                    cooldown_counter = cooldown_frames

                frame_idx += 1


# Compatibility alias for checkpoints and older experiment metadata.
PETANet = AWMJEHNet
