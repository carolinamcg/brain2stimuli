import torch
from torch import nn
import torch.nn.functional as F
import math

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from transformer import EncoderViT
from metrics import MetricHandler
import time


# torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ViTransformer(nn.Module):
    def __init__(
        self,
        d_model,
        patch_dim,
        num_patches, 
        num_layers,
        num_heads,
        ff_hidden_size,
        att_dropout_rate=0.1,
        dropout_rate=0.1,
        standard1Dpe=True,
    ) -> None:
        super().__init__()

        self.encoder = EncoderViT(
            d_model,
            patch_dim,
            num_patches, 
            num_layers,
            num_heads,
            ff_hidden_size,
            att_dropout_rate,
            dropout_rate,
            standard1Dpe,
        )

        self.regresser = nn.Linear(d_model, patch_dim)
        self.act_fun = nn.Sigmoid()
        self.criterion = nn.SmoothL1Loss(reduction="mean")
        # self.metrics_classif = MetricHandler()

    def forward(self, x):
        x = self.encoder(x)
        logits = self.regresser(x)
        return self.act_fun(logits) #(bs, num_patches, patch_dim)

    def compute_loss(self, logits, mask_indices, targets):
        '''
        logits (torch.tensor): shape = (bs, num_patches, patch_dim)
        mask_indices (torch.long): shape = (bs, num_patches)
        targets (torch.tensor): shape = (bs, num_patches, patch_dim)
        '''
        loss = self.criterion(logits[mask_indices == 0], targets[mask_indices == 0])
        del logits
        return loss

    def compute_error(self, logits, mask_indices, targets):
        preds = logits[mask_indices == 0]
        labels = targets[mask_indices == 0]
        error = (preds - labels).abs().mean()

        del logits
        return error, preds, labels
    

# TODO: sigmoid and BCE?
class ClassifViT(nn.Module):
    def __init__(
        self,
        d_model,
        patch_dim,
        num_patches, 
        num_layers,
        num_heads,
        ff_hidden_size,
        att_dropout_rate=0.1,
        dropout_rate=0.1,
        standard1Dpe=True,
        class_token=True,
        num_classes=2,
        pretrain_weights=None,
    ) -> None:
        super().__init__()

        self.encoder = EncoderViT(
            d_model,
            patch_dim,
            num_patches, 
            num_layers,
            num_heads,
            ff_hidden_size,
            att_dropout_rate,
            dropout_rate,
            standard1Dpe,
            class_token,
        )

        self.classifier = nn.Linear(d_model, num_classes)
        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.metrics_classif = MetricHandler()

        if pretrain_weights:
            self.initialize(pretrain_weights)

    def initialize(self, load_weights_path):
        print("Loading pre-trained model weights...")
        pretrain_dict = torch.load(load_weights_path, weights_only=True)["model_state_dict"]
        model_dict = self.state_dict()
        pretrain_dict_updt = {k: v for k, v in pretrain_dict.items() if k in model_dict}
        model_dict.update(pretrain_dict_updt) 
        self.load_state_dict(model_dict)

    def forward(self, x):
        x = self.encoder(x)
        logits = self.classifier(x)
        return logits #(bs, num_patches + 1, patch_dim)

    def compute_loss(self, logits, targets):
        '''
        logits (torch.tensor): shape = (bs, num_patches, num_classes)
        targets (torch.tensor): shape = (bs,); has the index of the gt class for each frame in the batch
        '''
        classif_logits = logits[:, 0, :] #(bs, num_classes)
        loss = self.criterion(classif_logits, targets)
        self.metrics_classif.update_metrics(classif_logits, targets, loss)
        del logits, classif_logits
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


if __name__ == "__main__":
    model = TemporalTransformer(
        in_dim=3,
        d_model=64,
        num_regions=3,
        timesteps=5,  # =history=max_seq_len for positional encoder
        num_layers=1,
        num_heads=1,
        ff_hidden_size=32,
        att_dropout_rate=0,
        dropout_rate=0,
        standard1Dpe=True,
    )

    model.to(device)
    #x = model.encoder.embedding(torch.zeros(2, 3*5, 3, device=device))
    input = torch.zeros(2, 3*5, 3, device=device)
    x = model(input)
    mask_indices = torch.zeros(2, 3*5, device=device)
    mask_indices[1, :] = torch.arange(3*5, dtype=torch.long, device=device)
    tini = time.time()
    loss = model.compute_loss(x, mask_indices, input)
    print(time.time() - tini)
    print(x.shape)
    print(loss)








"""
class TemporalTransformer(nn.Module):
    def __init__(
        self,
        in_dim,
        d_model,
        num_regions,
        timesteps,  # =history=max_seq_len for positional encoder
        num_layers,
        num_heads,
        ff_hidden_size,
        att_dropout_rate=0.1,
        dropout_rate=0.1,
        standard1Dpe=True,
    ) -> None:
        super().__init__()

        self.num_regions = num_regions
        self.timesteps = timesteps
        self.in_dim = in_dim

        self.encoder = EncoderTransformer(
            in_dim,
            d_model,
            num_regions,
            timesteps,  # =history=max_seq_len for positional encoder
            num_layers,
            num_heads,
            ff_hidden_size,
            att_dropout_rate,
            dropout_rate,
            standard1Dpe,
        )

        self.regresser = nn.Linear(d_model, in_dim)
        self.act_fun = nn.Sigmoid()
        self.criterion = nn.SmoothL1Loss(reduction="mean")
        # self.metrics_classif = MetricHandler()

    def forward(self, x):
        x = self.encoder(x)
        logits = self.regresser(x)
        return self.act_fun(logits)

    def compute_loss(self, logits, mask_indices, targets):
        logits_without_sep = logits.view(-1, self.num_regions, self.timesteps+1, self.in_dim)[:, :, :-1, :]
        logits_without_sep = logits_without_sep.contiguous().view(-1, self.num_regions*self.timesteps, self.in_dim)
        loss = self.criterion(logits_without_sep[mask_indices == 0], targets[mask_indices == 0])
        del logits, logits_without_sep
        return loss

    def compute_error(self, logits, mask_indices, targets):
        logits_without_sep = logits.view(-1, self.num_regions, self.timesteps+1, self.in_dim)[:, :, :-1, :]
        logits_without_sep = logits_without_sep.contiguous().view(-1, self.num_regions*self.timesteps, self.in_dim)

        preds = logits_without_sep[mask_indices == 0]
        labels = targets[mask_indices == 0]
        error_per_voxel = []
        for dim in range(targets.shape[-1]):
            error = (preds[:, dim] - labels[:, dim]).abs().mean()
            error_per_voxel.append(error.item())

        del logits, logits_without_sep
        return error_per_voxel, preds, labels
"""
