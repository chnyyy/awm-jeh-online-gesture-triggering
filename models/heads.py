import torch
import torch.nn as nn
import torch.nn.functional as F


class ActivationHead(nn.Module):
    """
    Predicts whether current frame belongs to a valid gesture or non-gesture.
    Binary classification: gesture vs non-gesture.
    """
    def __init__(self, input_dim, hidden_dim=256):
        super(ActivationHead, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (B, T, input_dim)
        Returns:
            activation: (B, T, 1) - sigmoid probability
        """
        B, T, C = x.shape
        x = x.reshape(B * T, C)

        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)

        x = x.reshape(B, T, 1)
        return torch.sigmoid(x)


class ClassificationHead(nn.Module):
    """
    Predicts gesture class at each time step.
    """
    def __init__(self, input_dim, num_classes, hidden_dim=256):
        super(ClassificationHead, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        """
        Args:
            x: (B, T, input_dim)
        Returns:
            logits: (B, T, num_classes)
        """
        B, T, C = x.shape
        x = x.reshape(B * T, C)

        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)

        x = x.reshape(B, T, -1)
        return x


class ProgressHead(nn.Module):
    """
    Predicts gesture progress/phase.
    Can output continuous progress [0, 1] or discrete phases.
    """
    def __init__(self, input_dim, num_phases=4, hidden_dim=256, continuous=True):
        super(ProgressHead, self).__init__()
        self.continuous = continuous
        self.num_phases = num_phases

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)

        if continuous:
            self.fc2 = nn.Linear(hidden_dim, 1)
        else:
            self.fc2 = nn.Linear(hidden_dim, num_phases)

    def forward(self, x):
        """
        Args:
            x: (B, T, input_dim)
        Returns:
            progress: (B, T, 1) if continuous, (B, T, num_phases) if discrete
        """
        B, T, C = x.shape
        x = x.reshape(B * T, C)

        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)

        if self.continuous:
            x = x.reshape(B, T, 1)
            x = torch.sigmoid(x)  # Bound to [0, 1]
        else:
            x = x.reshape(B, T, self.num_phases)

        return x


class TriggerHead(nn.Module):
    """
    Predicts whether to trigger gesture recognition at current time step.
    Binary decision: trigger now or wait.
    """
    def __init__(self, input_dim, hidden_dim=256):
        super(TriggerHead, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (B, T, input_dim)
        Returns:
            trigger: (B, T, 1) - sigmoid probability
        """
        B, T, C = x.shape
        x = x.reshape(B * T, C)

        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.fc2(x)

        x = x.reshape(B, T, 1)
        return torch.sigmoid(x)


class PhaseConditionedHazardHead(nn.Module):
    """Competing first-event risks: wait, or trigger one gesture class."""
    def __init__(self, input_dim, num_classes, hidden_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim + 2, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, num_classes + 1)

    def forward(self, temporal_features, activation, progress):
        x = torch.cat([temporal_features, activation, progress], dim=-1)
        B, T, C = x.shape
        x = x.reshape(B * T, C)
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        return self.fc2(x).reshape(B, T, -1)


class EvidenceAccumulator(nn.Module):
    """
    Evidence accumulation module for stable prediction.
    Accumulates evidence over time with exponential decay.
    """
    def __init__(self, num_classes, decay=0.9, activation_gated_reset=False):
        super(EvidenceAccumulator, self).__init__()
        self.decay = decay
        self.num_classes = num_classes
        self.activation_gated_reset = activation_gated_reset
        self.evidence_transform = nn.Linear(num_classes, num_classes)
        nn.init.eye_(self.evidence_transform.weight)
        nn.init.zeros_(self.evidence_transform.bias)

    def forward(self, class_logits, activation, progress):
        """
        Args:
            class_logits: (B, T, num_classes)
            activation: (B, T, 1)
            progress: (B, T, 1)
        Returns:
            accumulated_logits: (B, T, num_classes)
            evidence: (B, T, num_classes)
        """
        B, T, C = class_logits.shape
        device = class_logits.device

        # Initialize evidence
        evidence = torch.zeros(B, C, device=device)
        accumulated_logits = []
        evidence_history = []

        for t in range(T):
            # Get current predictions
            curr_logits = class_logits[:, t, :]  # (B, C)
            curr_activation = activation[:, t, :]  # (B, 1)
            curr_progress = progress[:, t, :]  # (B, 1)

            # Compute evidence increment
            # Weight by activation and progress
            weight = curr_activation * (1 + curr_progress)  # (B, 1)
            evidence_increment = torch.softmax(curr_logits, dim=-1) * weight  # (B, C)

            # In continuous streams, suppress evidence from a previous gesture
            # while retaining normal accumulation inside active gesture regions.
            retention = self.decay
            if self.activation_gated_reset:
                retention = retention * curr_activation
            evidence = retention * evidence + evidence_increment

            # Transform evidence to logits
            curr_accumulated = self.evidence_transform(evidence)

            accumulated_logits.append(curr_accumulated)
            evidence_history.append(evidence.clone())

        accumulated_logits = torch.stack(accumulated_logits, dim=1)  # (B, T, C)
        evidence_history = torch.stack(evidence_history, dim=1)  # (B, T, C)

        return accumulated_logits, evidence_history
