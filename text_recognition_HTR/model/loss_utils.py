import torch.nn as nn

class ActivationLoss(nn.Module):
    def __init__(self, criterion, attn_weight=1):
        super(ActivationLoss, self).__init__()
        self.criterion = criterion          # Standard CrossEntropyLoss
        self.attn_weight = attn_weight  # Weight for the attention loss component
        self.loss = nn.L1Loss(reduction='mean')

    def forward(self, preds, target, pred_activation, gt_activation):
        cross_entropy_loss = self.criterion(preds, target)
        activation_loss = self.loss(pred_activation, gt_activation)
        weighted_loss = cross_entropy_loss + self.attn_weight * activation_loss

        self.cross_entropy_loss = cross_entropy_loss
        self.activation_loss = activation_loss
        return weighted_loss