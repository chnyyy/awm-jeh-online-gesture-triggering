import torch
import torch.nn as nn
import torch.nn.functional as F


class AWMJEHLoss(nn.Module):
    """
    Training losses for AWM-JEH and the protocol-compatible baselines.

    The class name is retained so existing checkpoints and scripts can load
    older experiment files without migration.
    """

    def __init__(self, config):
        super(AWMJEHLoss, self).__init__()

        self.lambda_cls = config['loss']['lambda_cls']
        self.lambda_act = config['loss']['lambda_act']
        self.lambda_prog = config['loss']['lambda_prog']
        self.lambda_trig = config['loss']['lambda_trig']
        self.lambda_stable = config['loss']['lambda_stable']
        self.lambda_early = config['loss']['lambda_early']
        self.lambda_margin = float(config['loss'].get('lambda_margin', 0.0))
        self.class_margin = float(config['loss'].get('class_margin', 0.3))
        self.lambda_decision_risk = config['loss'].get('lambda_decision_risk', 0.0)
        self.decision_risk_costs = config['loss'].get('decision_risk_costs', {})
        self.trigger_objective = config['loss'].get('trigger_objective', 'bce')
        self.awm_window_start = float(config['loss'].get('awm_window_start', 0.25))
        self.awm_window_end = float(config['loss'].get('awm_window_end', 0.65))
        self.awm_background_focal_gamma = float(
            config['loss'].get('awm_background_focal_gamma', 2.0)
        )

        self.ce_loss = nn.CrossEntropyLoss()
        self.l1_loss = nn.L1Loss()

    def set_class_weights(self, class_weights):
        """Update classification loss weights after dataset statistics are known."""
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)

    def classification_loss(self, class_logits, labels, mask=None):
        """
        Classification loss on valid gesture frames.

        Args:
            class_logits: (B, T, num_classes)
            labels: (B,) or (B, T)
            mask: (B, T) - 1 for valid frames, 0 for padding
        """
        B, T, C = class_logits.shape

        if len(labels.shape) == 1:
            # Same label for all frames
            labels = labels.unsqueeze(1).expand(B, T)  # (B, T)

        # Reshape
        class_logits = class_logits.reshape(B * T, C)
        labels = labels.reshape(B * T)

        if mask is not None:
            mask = mask.reshape(B * T).bool()
            class_logits = class_logits[mask]
            labels = labels[mask]

        if labels.numel() == 0:
            return class_logits.sum() * 0.0

        loss = self.ce_loss(class_logits, labels)
        return loss

    def hardest_class_margin_loss(self, class_logits, labels, mask=None):
        """Separate the true class from the highest-scoring wrong class."""
        B, T, C = class_logits.shape
        if labels.dim() == 1:
            labels = labels.unsqueeze(1).expand(B, T)

        flat_logits = class_logits.reshape(B * T, C)
        flat_labels = labels.reshape(B * T).long()
        if mask is not None:
            valid = mask.reshape(B * T).bool()
            flat_logits = flat_logits[valid]
            flat_labels = flat_labels[valid]
        if flat_labels.numel() == 0:
            return class_logits.sum() * 0.0

        true_logits = flat_logits.gather(1, flat_labels.unsqueeze(1)).squeeze(1)
        wrong_logits = flat_logits.clone()
        wrong_logits.scatter_(1, flat_labels.unsqueeze(1), float('-inf'))
        hardest_wrong = wrong_logits.max(dim=1).values
        return F.relu(self.class_margin - true_logits + hardest_wrong).mean()

    def activation_loss(self, activation_pred, activation_gt, mask=None):
        """
        Activation loss for gesture/non-gesture detection.

        Args:
            activation_pred: (B, T, 1) - predicted probabilities
            activation_gt: (B, T) - ground truth 0/1
            mask: (B, T) - valid frames
        """
        B, T, _ = activation_pred.shape
        activation_pred = activation_pred.squeeze(-1)  # (B, T)

        if mask is not None:
            activation_pred = activation_pred[mask.bool()]
            activation_gt = activation_gt[mask.bool()]
        else:
            activation_pred = activation_pred.reshape(-1)
            activation_gt = activation_gt.reshape(-1)

        if activation_pred.numel() == 0:
            return activation_pred.sum() * 0.0

        device_type = activation_pred.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            loss = F.binary_cross_entropy(
                activation_pred.float().clamp(1e-6, 1 - 1e-6),
                activation_gt.float()
            )
        return loss

    def progress_loss(self, progress_pred, progress_gt, mask=None):
        """
        Progress loss for phase estimation.

        Args:
            progress_pred: (B, T, 1)
            progress_gt: (B, T)
            mask: (B, T)
        """
        B, T, _ = progress_pred.shape
        progress_pred = progress_pred.squeeze(-1)  # (B, T)

        if mask is not None:
            progress_pred = progress_pred[mask.bool()]
            progress_gt = progress_gt[mask.bool()]
        else:
            progress_pred = progress_pred.reshape(-1)
            progress_gt = progress_gt.reshape(-1)

        loss = self.l1_loss(progress_pred, progress_gt.float())
        return loss

    def trigger_loss(self, trigger_pred, trigger_gt, mask=None):
        """
        Trigger loss for trigger decision.

        Args:
            trigger_pred: (B, T, 1)
            trigger_gt: (B, T) - 1 if should trigger, 0 otherwise
            mask: (B, T)
        """
        B, T, _ = trigger_pred.shape
        trigger_pred = trigger_pred.squeeze(-1)  # (B, T)

        if mask is not None:
            trigger_pred = trigger_pred[mask.bool()]
            trigger_gt = trigger_gt[mask.bool()]
        else:
            trigger_pred = trigger_pred.reshape(-1)
            trigger_gt = trigger_gt.reshape(-1)

        if trigger_pred.numel() == 0:
            return trigger_pred.sum() * 0.0

        device_type = trigger_pred.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            loss = F.binary_cross_entropy(
                trigger_pred.float().clamp(1e-6, 1 - 1e-6),
                trigger_gt.float()
            )
        return loss

    def hazard_trigger_loss(self, trigger_pred, trigger_gt, activation_gt, mask=None):
        """Negative log-likelihood of the first valid trigger in each event."""
        q = trigger_pred.squeeze(-1).float().clamp(1e-6, 1 - 1e-6)
        trigger_gt = trigger_gt.float()
        activation_gt = activation_gt.float()
        valid = torch.ones_like(trigger_gt, dtype=torch.bool) if mask is None else mask.bool()

        targets = torch.zeros_like(trigger_gt)
        eligible = torch.zeros_like(valid)
        B, T = trigger_gt.shape
        for b in range(B):
            event_triggered = False
            previous_trigger = 0.0
            for t in range(T):
                if not valid[b, t]:
                    previous_trigger = float(trigger_gt[b, t])
                    continue
                if activation_gt[b, t] < 0.5:
                    event_triggered = False
                    eligible[b, t] = True
                elif not event_triggered:
                    eligible[b, t] = True
                    is_first_trigger = trigger_gt[b, t] >= 0.5 and previous_trigger < 0.5
                    if is_first_trigger:
                        targets[b, t] = 1.0
                        event_triggered = True
                previous_trigger = float(trigger_gt[b, t])

        if not eligible.any():
            return q.sum() * 0.0
        positive = eligible & (targets > 0.5)
        negative = eligible & ~positive
        positive_loss = -torch.log(q[positive]).mean() if positive.any() else q.sum() * 0.0
        negative_loss = -torch.log1p(-q[negative]).mean() if negative.any() else q.sum() * 0.0
        return positive_loss + negative_loss

    def competing_hazard_loss(
            self, hazard_logits, trigger_gt, activation_gt, labels, mask=None):
        """First-event likelihood over wait versus class-conditioned trigger risks."""
        trigger_gt = trigger_gt.float()
        activation_gt = activation_gt.float()
        valid = torch.ones_like(trigger_gt, dtype=torch.bool) if mask is None else mask.bool()
        if labels.dim() == 1:
            labels = labels.unsqueeze(1).expand_as(trigger_gt)

        targets = torch.zeros_like(labels, dtype=torch.long)
        eligible = torch.zeros_like(valid)
        positive = torch.zeros_like(valid)
        B, T = trigger_gt.shape
        for b in range(B):
            event_triggered = False
            previous_trigger = 0.0
            for t in range(T):
                if not valid[b, t]:
                    previous_trigger = float(trigger_gt[b, t])
                    continue
                if activation_gt[b, t] < 0.5:
                    event_triggered = False
                    eligible[b, t] = True
                elif not event_triggered:
                    eligible[b, t] = True
                    is_first = trigger_gt[b, t] >= 0.5 and previous_trigger < 0.5
                    if is_first:
                        targets[b, t] = labels[b, t].long() + 1
                        positive[b, t] = True
                        event_triggered = True
                previous_trigger = float(trigger_gt[b, t])

        if not eligible.any():
            return hazard_logits.sum() * 0.0
        per_frame = F.cross_entropy(
            hazard_logits.reshape(-1, hazard_logits.shape[-1]),
            targets.reshape(-1), reduction='none'
        ).reshape_as(trigger_gt)
        negative = eligible & ~positive
        positive_loss = per_frame[positive].mean() if positive.any() else per_frame.sum() * 0.0
        negative_loss = per_frame[negative].mean() if negative.any() else per_frame.sum() * 0.0
        return positive_loss + negative_loss

    def joint_evidence_hazard_loss(
            self, trigger_pred, class_logits, trigger_gt,
            activation_gt, labels, mask=None):
        """Competing-risk likelihood h(t,c)=q(t)P(c|evidence_t)."""
        q = trigger_pred.squeeze(-1).float().clamp(1e-6, 1 - 1e-6)
        class_log_probs = F.log_softmax(class_logits.float(), dim=-1)
        trigger_gt = trigger_gt.float()
        activation_gt = activation_gt.float()
        valid = torch.ones_like(trigger_gt, dtype=torch.bool) if mask is None else mask.bool()
        if labels.dim() == 1:
            labels = labels.unsqueeze(1).expand_as(trigger_gt)

        eligible = torch.zeros_like(valid)
        positive = torch.zeros_like(valid)
        B, T = trigger_gt.shape
        for b in range(B):
            event_triggered = False
            previous_trigger = 0.0
            for t in range(T):
                if not valid[b, t]:
                    previous_trigger = float(trigger_gt[b, t])
                    continue
                if activation_gt[b, t] < 0.5:
                    event_triggered = False
                    eligible[b, t] = True
                elif not event_triggered:
                    eligible[b, t] = True
                    is_first = trigger_gt[b, t] >= 0.5 and previous_trigger < 0.5
                    if is_first:
                        positive[b, t] = True
                        event_triggered = True
                previous_trigger = float(trigger_gt[b, t])

        if not eligible.any():
            return q.sum() * 0.0
        negative = eligible & ~positive
        true_log_prob = class_log_probs.gather(
            -1, labels.long().clamp(min=0).unsqueeze(-1)
        ).squeeze(-1)
        positive_loss = (
            -(torch.log(q[positive]) + true_log_prob[positive]).mean()
            if positive.any() else q.sum() * 0.0
        )
        negative_loss = (
            -torch.log1p(-q[negative]).mean()
            if negative.any() else q.sum() * 0.0
        )
        return positive_loss + negative_loss

    def window_marginalized_joint_hazard_loss(
            self, trigger_pred, class_logits, trigger_gt,
            activation_gt, progress_gt, labels, mask=None):
        """Marginalize the first correct trigger over each valid decision window."""
        q = trigger_pred.squeeze(-1).float().clamp(1e-6, 1 - 1e-6)
        class_log_probs = F.log_softmax(class_logits.float(), dim=-1)
        trigger_gt = trigger_gt.float()
        activation_gt = activation_gt.float()
        progress_gt = progress_gt.float().clamp(0, 1)
        valid = torch.ones_like(trigger_gt, dtype=torch.bool) if mask is None else mask.bool()
        if labels.dim() == 1:
            labels = labels.unsqueeze(1).expand_as(trigger_gt)

        event_losses = []
        background = valid & (activation_gt < 0.5)
        B, T = trigger_gt.shape
        for b in range(B):
            t = 0
            while t < T:
                if not valid[b, t] or activation_gt[b, t] < 0.5:
                    t += 1
                    continue

                start = t
                while t < T and valid[b, t] and activation_gt[b, t] >= 0.5:
                    t += 1
                end = t

                event_progress = progress_gt[b, start:end]
                window_rel = torch.nonzero(
                    (event_progress >= self.awm_window_start)
                    & (event_progress <= self.awm_window_end),
                    as_tuple=False
                ).flatten()
                if window_rel.numel() == 0:
                    continue

                segment_q = q[b, start:end]
                log_survival = torch.log1p(-segment_q)
                exclusive_survival = torch.cat([
                    log_survival.new_zeros(1),
                    torch.cumsum(log_survival, dim=0)[:-1]
                ])
                segment_labels = labels[b, start:end].long().clamp(min=0)
                true_log_prob = class_log_probs[b, start:end].gather(
                    -1, segment_labels.unsqueeze(-1)
                ).squeeze(-1)
                log_correct_first_trigger = (
                    exclusive_survival + torch.log(segment_q) + true_log_prob
                )
                allowed = log_correct_first_trigger[window_rel]
                event_losses.append(-torch.logsumexp(allowed, dim=0))

        event_loss = (
            torch.stack(event_losses).mean()
            if event_losses else q.sum() * 0.0
        )
        background_loss = (
            -(q[background].pow(self.awm_background_focal_gamma)
              * torch.log1p(-q[background])).mean()
            if background.any() else q.sum() * 0.0
        )
        return event_loss + background_loss

    def phase_conditioned_decision_risk(
            self, trigger_pred, class_logits, labels, activation_gt,
            progress_gt, mask=None):
        """Expected online decision risk for triggering now versus waiting."""
        B, T, C = class_logits.shape
        if labels.dim() == 1:
            labels = labels.unsqueeze(1).expand(B, T)

        true_class_prob = torch.softmax(class_logits, dim=-1).gather(
            -1, labels.clamp(min=0).unsqueeze(-1)
        ).squeeze(-1).detach()
        q = trigger_pred.squeeze(-1)
        activation = activation_gt.float()
        progress = progress_gt.float().clamp(0, 1)

        c_fp = float(self.decision_risk_costs.get('false_trigger', 1.0))
        c_wrong = float(self.decision_risk_costs.get('wrong_class', 1.0))
        c_early = float(self.decision_risk_costs.get('early_trigger', 0.5))
        c_delay = float(self.decision_risk_costs.get('delay', 0.5))

        trigger_now_cost = (
            c_fp * (1.0 - activation)
            + activation * (
                c_wrong * (1.0 - true_class_prob)
                + c_early * true_class_prob * (1.0 - progress)
            )
        )
        wait_cost = c_delay * activation * true_class_prob * progress
        risk = q * trigger_now_cost + (1.0 - q) * wait_cost

        if mask is not None:
            risk = risk[mask.bool()]
        if risk.numel() == 0:
            return q.sum() * 0.0
        return risk.mean()

    def stability_loss(self, class_logits, mask=None):
        """
        Stability loss to prevent prediction flipping.
        Penalize differences between consecutive frames.

        Args:
            class_logits: (B, T, num_classes)
            mask: (B, T)
        """
        B, T, C = class_logits.shape

        if T <= 1:
            return torch.tensor(0.0, device=class_logits.device)

        # Compute probabilities
        probs = F.softmax(class_logits, dim=-1)  # (B, T, C)

        # Compute KL divergence between consecutive frames
        probs_curr = probs[:, 1:, :]  # (B, T-1, C)
        probs_prev = probs[:, :-1, :]  # (B, T-1, C)

        # KL(curr || prev)
        kl_div = F.kl_div(
            torch.log(probs_curr + 1e-8),
            probs_prev,
            reduction='none'
        ).sum(dim=-1)  # (B, T-1)

        if mask is not None:
            mask_curr = mask[:, 1:]
            kl_div = kl_div[mask_curr.bool()]

        loss = kl_div.mean()
        return loss

    def early_reward_loss(self, class_logits, labels, progress_gt, mask=None):
        """
        Encourage early correct prediction.
        Reward models that can correctly predict earlier in the sequence.

        Args:
            class_logits: (B, T, num_classes)
            labels: (B,) or (B, T)
            progress_gt: (B, T), normalized against the complete gesture
            mask: (B, T)
        """
        B, T, C = class_logits.shape

        if len(labels.shape) == 1:
            labels = labels.unsqueeze(1).expand(B, T)

        per_frame_ce = F.cross_entropy(
            class_logits.reshape(B * T, C),
            labels.reshape(B * T),
            reduction='none'
        ).reshape(B, T)
        progress_gt = progress_gt.float().clamp(0, 1)
        early_weights = 1.0 + (1.0 - progress_gt)
        frame_loss = per_frame_ce * early_weights

        if mask is not None:
            frame_loss = frame_loss * mask.float()
            loss = frame_loss.sum() / mask.sum().clamp(min=1)
        else:
            loss = frame_loss.mean()

        return loss

    def forward(self, outputs, targets):
        """
        Compute total loss.

        Args:
            outputs: Dict from model forward pass
            targets: Dict with 'labels', 'activation', 'progress', 'trigger', 'mask'

        Returns:
            total_loss: Scalar tensor
            loss_dict: Dictionary of individual losses
        """
        # Extract outputs
        class_logits = outputs.get('accumulated_logits', outputs['class_logits'])
        activation_pred = outputs['activation']
        progress_pred = outputs['progress']
        trigger_pred = outputs['trigger']

        # Extract targets
        labels = targets['labels']
        activation_gt = targets.get('activation', None)
        progress_gt = targets.get('progress', None)
        trigger_gt = targets.get('trigger', None)
        default_mask = targets.get('mask', None)
        cls_mask = targets.get('classification_mask', default_mask)
        activation_mask = targets.get('activation_mask', default_mask)
        progress_mask = targets.get('progress_mask', default_mask)
        trigger_mask = targets.get('trigger_mask', default_mask)
        stability_mask = targets.get('stability_mask', cls_mask)

        # Compute individual losses
        loss_cls = self.classification_loss(class_logits, labels, cls_mask)

        loss_dict = {'loss_cls': loss_cls}
        total_loss = self.lambda_cls * loss_cls

        if self.lambda_margin > 0:
            loss_margin = self.hardest_class_margin_loss(
                class_logits, labels, cls_mask
            )
            loss_dict['loss_margin'] = loss_margin
            total_loss += self.lambda_margin * loss_margin

        if activation_gt is not None:
            loss_act = self.activation_loss(activation_pred, activation_gt, activation_mask)
            loss_dict['loss_act'] = loss_act
            total_loss += self.lambda_act * loss_act

        if progress_gt is not None:
            loss_prog = self.progress_loss(progress_pred, progress_gt, progress_mask)
            loss_dict['loss_prog'] = loss_prog
            total_loss += self.lambda_prog * loss_prog

        if trigger_gt is not None:
            if (
                self.trigger_objective == 'window_marginalized_joint_hazard'
                and activation_gt is not None
            ):
                loss_trig = self.window_marginalized_joint_hazard_loss(
                    trigger_pred, class_logits, trigger_gt, activation_gt,
                    progress_gt, labels, trigger_mask
                )
            elif self.trigger_objective == 'joint_evidence_hazard' and activation_gt is not None:
                loss_trig = self.joint_evidence_hazard_loss(
                    trigger_pred, class_logits, trigger_gt, activation_gt,
                    labels, trigger_mask
                )
            elif self.trigger_objective == 'competing_hazard' and activation_gt is not None:
                loss_trig = self.competing_hazard_loss(
                    outputs['class_hazard_logits'], trigger_gt, activation_gt,
                    labels, trigger_mask
                )
            elif self.trigger_objective == 'hazard' and activation_gt is not None:
                loss_trig = self.hazard_trigger_loss(
                    trigger_pred, trigger_gt, activation_gt, trigger_mask
                )
            else:
                loss_trig = self.trigger_loss(trigger_pred, trigger_gt, trigger_mask)
            loss_dict['loss_trig'] = loss_trig
            total_loss += self.lambda_trig * loss_trig

            if self.lambda_decision_risk > 0 and activation_gt is not None and progress_gt is not None:
                loss_risk = self.phase_conditioned_decision_risk(
                    trigger_pred, class_logits, labels, activation_gt,
                    progress_gt, trigger_mask
                )
                loss_dict['loss_decision_risk'] = loss_risk
                total_loss += self.lambda_decision_risk * loss_risk

        loss_stable = self.stability_loss(class_logits, stability_mask)
        loss_dict['loss_stable'] = loss_stable
        total_loss += self.lambda_stable * loss_stable

        if progress_gt is not None:
            loss_early = self.early_reward_loss(
                class_logits, labels, progress_gt, cls_mask
            )
            loss_dict['loss_early'] = loss_early
            total_loss += self.lambda_early * loss_early

        loss_dict['total_loss'] = total_loss

        return total_loss, loss_dict


# Compatibility alias for older experiment metadata.
PETANetLoss = AWMJEHLoss
