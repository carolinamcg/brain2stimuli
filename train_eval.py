import torch
from torch.optim.lr_scheduler import StepLR
from torch.nn.utils import clip_grad_value_

import matplotlib.pyplot as plt
import os
import numpy as np
import time
import logging
import pandas as pd

plt.style.use("ggplot")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SaveBestModel:
    """
    Class to save the best model while training. If the current epoch's
    validation loss is less than the previous least less, then save the
    model state.

    https://debuggercafe.com/saving-and-loading-the-best-model-in-pytorch/
    """

    def __init__(self, debug=True, best_valid_loss=float("inf")):
        self.debug = debug
        self.best_valid_loss = best_valid_loss
        self.checkpoint_metric = None

    def define_checkpoint_metric(self, checkpoint_metric):
        self.checkpoint_metric = checkpoint_metric

    def __call__(self, current_valid_loss, epoch, model, optimizer, path):  # criterion,

        os.makedirs(path, exist_ok=True)

        if self.debug is True and epoch % 10 == 0:  # and epoch != 0:
            # save weights in intervals of 10 epochs

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': criterion,
                },
                path + f"epoch{epoch}.pth",
            )

        if current_valid_loss < self.best_valid_loss:
            self.best_valid_loss = current_valid_loss
            # print(f"\nBest validation loss: {self.best_valid_loss}")
            print(
                f"Saving best model for epoch: {epoch}, Best {self.checkpoint_metric}: {self.best_valid_loss}\n"
            )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': criterion,
                },
                path + "best_model.pth",
            )


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                                Default: 0
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, loss):
        score = loss

        if self.best_score is None:
            self.best_score = score
        elif score + self.min_delta >= self.best_score:  # if loss does not improve
            # it's considered an improvement, only if the loss us lower than the
            # previous best score by a margin of min_delta
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


class NoamOpt:
    "Optim wrapper that implements rate."

    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0

    def step(self):
        "Update parameters and rate"
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p["lr"] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        "Implement `lrate` above"
        if step is None:
            step = self._step
        return self.factor * (
            self.model_size ** (-0.5)
            * min(step ** (-0.5), step * self.warmup ** (-1.5))
        )


class MaskedIMTraining:
    def __init__(
        self,
        model,
        model_name,
        optimizer,
        scheduler=False,
        step_size=30,
        gamma=0.1,
        base_path=os.getcwd(),
        debug=True,
    ):
        self.model = model
        self.history = {}
        self.optimizer = optimizer  # if this is not defined (None), the train funtction will use the NoAmOpt class
        if optimizer is None:
            self.schedulerLR = None
            print("NOAMP does not need scheduler for LR!!!")
        else:
            self.schedulerLR = (
                StepLR(optimizer, step_size=step_size, gamma=gamma)
                if scheduler
                else None
            )

        self.earlystopper = EarlyStopping(patience=20, min_delta=0)
        self.NoAmp = True if optimizer is None else False
        self.model_name = model_name
        self.clip = False
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        os.makedirs(os.path.join(base_path, model_name), exist_ok=True)
        self.saver = SaveBestModel(debug=debug)

    def print_parameters(self):
        # total parameters and trainable parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"{total_params:,} total parameters.")
        total_trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"{total_trainable_params:,} training parameters.\n")

    def check_grads(self):
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                # if name not in self.grad_dict.keys():
                #     self.grad_dict[name] = []
                print(name, parameter.grad.norm().item())
                # self.grad_dict[name].append(parameter.grad.norm().item())

    def get_std_opt(
        self,
        d_model,
        factor,
        training_steps,
        warmup_rate,
        lr=0,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=0.0,
    ):
        # training_steps = n_epohs* n_batches
        return NoamOpt(
            d_model,
            factor,
            warmup_rate * training_steps,
            torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            ),
        )

    def save_model(self, epoch, batch=None, name="final_model"):
        """
        Function to save the trained model to disk.
        """
        print(f"Saving final model...")
        path = self.base_path + "/{}/weights/".format(self.model_name)
        if self.NoAmp:
            optimizer = self.optimizer.optimizer
        else:
            optimizer = self.optimizer
        os.makedirs(path, exist_ok=True)
        if batch is None:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': self.criterion,
                },
                path + f"{name}.pth",
            )
        else:
            torch.save(
                {
                    "epoch": epoch,
                    "batch": batch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': self.criterion,
                },
                path + f"{name}.pth",
            )

    def save_plots(self):
        """
        Function to save the loss and accuracy plots to disk.
        """
        path = self.base_path + "/{}/plots/".format(self.model_name)
        os.makedirs(path, exist_ok=True)

        metrics = np.array([k.split("_")[1] for k in self.history.keys()])

        for metric in np.unique(metrics):
            # metric plots
            plt.figure(figsize=(10, 7))
            for k in self.history.keys():
                if metric in k:
                    plt.plot(self.history[k], linestyle="-", label=k)

            plt.xlabel("Epochs")
            plt.ylabel(metric)
            plt.legend()
            plt.savefig(path + metric + ".png")
            plt.close()

    def train(
        self,
        epochs,
        train_loader,
        valid_loader=None,
        checkpoint_metric="val_Loss",
        d_model=768,
        factor=2,
        warmup_rate=0.3,
        lr=0,
        betas=(0.9, 0.99),
        eps=1e-9,
        weight_decay=0.0,
        save_plots=True,
    ):
        self.saver.define_checkpoint_metric(checkpoint_metric)
        logger = logging.getLogger("")
        torch.cuda.empty_cache()

        nb_batches_train = len(train_loader)
        if self.optimizer == None:
            print("NoAmp optimizer being initialized!")
            self.NoAmp = True
            training_steps = epochs * nb_batches_train
            self.optimizer = self.get_std_opt(
                d_model,
                factor,
                training_steps,
                warmup_rate,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            )

        self.history["train_Loss"] = []
        if valid_loader is not None:
            self.history["val_Loss"] = []

        for epoch in range(epochs):
            tini = time.time()
            train_iterator = iter(train_loader)
            # train_acc = 0
            self.model.train()
            epoch_train_loss = 0

            for b, batch in enumerate(train_iterator):
                x = batch[0].to(device)
                mask_indices = batch[1].to(device)
                y = batch[2].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                loss = self.model.compute_loss(outs, mask_indices, y)

                self.model.zero_grad()  # ③ ==optimizer.zero_grad() if the model.parameters() are all inside that optimizer
                loss.backward()  # ④
                # self.check_grads()
                if self.clip:
                    clip_grad_value_(self.model.parameters(), 2)
                self.optimizer.step()  # ⑤

                epoch_train_loss += loss.item()

                del outs, x, mask_indices, loss, y

            tout = time.time()
            #print("N batches: ", b+1)
            self.history["train_Loss"].append(epoch_train_loss / (b + 1))

            if valid_loader is not None:
                # print('Evaluating on validation:')
                self.evaluate(valid_loader)

            # PRINTING RESULTS
            ex = "Epoch {}: ".format(epoch)
            for k, v in self.history.items():
                ex += "{}={:6.4f}, ".format(k, v[-1])
            logger.info(ex)
            logger.info(f"\n Train time for Epoch {epoch}: {tout - tini}s")

            if self.NoAmp:
                self.saver(
                    self.history[checkpoint_metric][-1],
                    epoch,
                    self.model,
                    self.optimizer.optimizer,
                    path=self.base_path + "/{}/weights/".format(self.model_name),
                )
            else:
                self.saver(
                    self.history[checkpoint_metric][-1],
                    epoch,
                    self.model,
                    self.optimizer,
                    path=self.base_path + "/{}/weights/".format(self.model_name),
                )

            self.earlystopper(epoch_train_loss)
            if self.earlystopper.early_stop:
                logger.info("Early stopping triggered")
                # save the trained model weights for a final time
                break
            elif self.schedulerLR is not None:
                self.schedulerLR.step()

        # save the trained model weights for a final time
        self.save_model(epoch)
        if save_plots:
            self.save_plots()

    def evaluate(self, data_loader):
        data_iterator = iter(data_loader)
        self.model.eval()
        val_loss = 0
        with torch.no_grad():
            for b, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                mask_indices = batch[1].to(device)
                y = batch[2].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                loss = self.model.compute_loss(outs, mask_indices, y)

                val_loss += loss.item()

                del outs, x, mask_indices, loss, y

            self.history["val_Loss"].append(val_loss / (b + 1))

            # val_metrics_dict = self.model.get_metrics()
            # self.model.reset_metrics()

            # for k, v in val_metrics_dict.items():
            #     if "val_" + k not in self.history.keys():
            #         self.history["val_" + k] = []
            #     self.history["val_" + k].append(torch.tensor(v).mean().item())
            

    def inference(
        self,
        data_loader,
        load_weights_path=None,
    ):
        """
        Same as test method, but no need for targets. No acc computation.
        """
        if load_weights_path is not None:
            print("Loading pre-trained model weights...")
            state_dict = torch.load(load_weights_path)
            self.model.load_state_dict(state_dict["model_state_dict"])
        data_iterator = iter(data_loader)
        self.model.eval()
        predictions, targets, masked_token_ids = [], [], []
        errors = torch.zeros(3)
        with torch.no_grad():
            for b, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                mask_indices = batch[1].to(device)
                y = batch[2].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                e, preds, _ = self.model.compute_error(outs, mask_indices, y)

                predictions.append(preds)
                targets.append(y)
                masked_token_ids.append(mask_indices)

                print(f"Batch {b}: Mean errors={e}")
                errors += torch.tensor(e)

                del outs, x, mask_indices, y, preds, _

        for voxel in range(errors.shape[0]):
            print(f"Average error voxel {voxel}={errors[voxel].item()/(b+1)}")
        return predictions, targets, masked_token_ids




class ClassifTraining:
    def __init__(
        self,
        model,
        model_name,
        optimizer,
        scheduler=False,
        step_size=30,
        gamma=0.1,
        early_stop_patience=20,
        min_delta=0,
        base_path=os.getcwd(),
        debug=True,
    ):
        self.model = model
        self.history = {}
        self.optimizer = optimizer  # if this is not defined (None), the train funtction will use the NoAmOpt class
        if optimizer is None:
            self.schedulerLR = None
            print("NOAMP does not need scheduler for LR!!!")
        else:
            self.schedulerLR = (
                StepLR(optimizer, step_size=step_size, gamma=gamma)
                if scheduler
                else None
            )

        self.earlystopper = EarlyStopping(patience=early_stop_patience, min_delta=min_delta)
        self.NoAmp = True if optimizer is None else False
        self.model_name = model_name
        self.clip = False
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        os.makedirs(os.path.join(base_path, model_name), exist_ok=True)
        self.saver = SaveBestModel(debug=debug)

    def print_parameters(self):
        # total parameters and trainable parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"{total_params:,} total parameters.")
        total_trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"{total_trainable_params:,} training parameters.\n")

    def check_grads(self):
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                # if name not in self.grad_dict.keys():
                #     self.grad_dict[name] = []
                print(name, parameter.grad.norm().item())
                # self.grad_dict[name].append(parameter.grad.norm().item())

    def get_std_opt(
        self,
        d_model,
        factor,
        training_steps,
        warmup_rate,
        lr=0,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=0.0,
    ):
        # training_steps = n_epohs* n_batches
        return NoamOpt(
            d_model,
            factor,
            warmup_rate * training_steps,
            torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            ),
        )

    def save_model(self, epoch, batch=None, name="final_model"):
        """
        Function to save the trained model to disk.
        """
        print(f"Saving final model...")
        path = self.base_path + "/{}/weights/".format(self.model_name)
        if self.NoAmp:
            optimizer = self.optimizer.optimizer
        else:
            optimizer = self.optimizer
        os.makedirs(path, exist_ok=True)
        if batch is None:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': self.criterion,
                },
                path + f"{name}.pth",
            )
        else:
            torch.save(
                {
                    "epoch": epoch,
                    "batch": batch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': self.criterion,
                },
                path + f"{name}.pth",
            )

    def save_plots(self):
        """
        Function to save the loss and accuracy plots to disk.
        """
        path = self.base_path + "/{}/plots/".format(self.model_name)
        os.makedirs(path, exist_ok=True)

        metrics = np.array([k.split("_")[1] for k in self.history.keys()])

        for metric in np.unique(metrics):
            # metric plots
            plt.figure(figsize=(10, 7))
            for k in self.history.keys():
                if metric in k:
                    plt.plot(self.history[k], linestyle="-", label=k)

            plt.xlabel("Epochs")
            plt.ylabel(metric)
            plt.legend()
            plt.savefig(path + metric + ".png")
            plt.close()


    def train(
        self,
        epochs,
        train_loader,
        valid_loader=None,
        checkpoint_metric="val_Loss",
        d_model=768,
        factor=2,
        warmup_rate=0.3,
        lr=0,
        betas=(0.9, 0.99),
        eps=1e-9,
        weight_decay=0.0,
        save_plots=True,
    ):
        self.saver.define_checkpoint_metric(checkpoint_metric)
        logger = logging.getLogger("")
        torch.cuda.empty_cache()

        nb_batches_train = len(train_loader)
        if self.optimizer == None:
            print("NoAmp optimizer being initialized!")
            self.NoAmp = True
            training_steps = epochs * nb_batches_train
            self.optimizer = self.get_std_opt(
                d_model,
                factor,
                training_steps,
                warmup_rate,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            )

        self.history["train_Loss"] = []
        if valid_loader is not None:
            self.history["val_Loss"] = []

        for epoch in range(epochs):
            tini = time.time()
            train_iterator = iter(train_loader)
            # train_acc = 0
            self.model.train()
            epoch_train_loss = 0

            for batch in train_iterator:
                x = batch[0].to(device)
                y = batch[1].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                loss = self.model.compute_loss(outs, y)

                self.model.zero_grad()  # ③ ==optimizer.zero_grad() if the model.parameters() are all inside that optimizer
                loss.backward()  # ④
                # self.check_grads()
                if self.clip:
                    clip_grad_value_(self.model.parameters(), 2)
                self.optimizer.step()  # ⑤

                epoch_train_loss += loss.item()

                del outs, x, loss, y

            tout = time.time()
            train_metrics_dict = (
                self.model.get_metrics()
            )  # metrics for each batch of this epoch
            self.model.reset_metrics()

            for k, v in train_metrics_dict.items():
                if "train_" + k not in self.history.keys():
                    self.history["train_" + k] = []
                self.history["train_" + k].append(torch.tensor(v).mean().item())
                if "Loss" in k:
                    epoch_train_loss = self.history["train_" + k][-1]

            del train_metrics_dict

            if valid_loader is not None:
                # print('Evaluating on validation:')
                self.evaluate(valid_loader)

            # PRINTING RESULTS
            ex = "Epoch {}: ".format(epoch)
            for k, v in self.history.items():
                ex += "{}={:6.4f}, ".format(k, v[-1])
            logger.info(ex)
            logger.info(f"\n Train time for Epoch {epoch}: {tout - tini}s")

            if self.NoAmp:
                self.saver(
                    self.history[checkpoint_metric][-1],
                    epoch,
                    self.model,
                    self.optimizer.optimizer,
                    path=self.base_path + "/{}/weights/".format(self.model_name),
                )
            else:
                self.saver(
                    self.history[checkpoint_metric][-1],
                    epoch,
                    self.model,
                    self.optimizer,
                    path=self.base_path + "/{}/weights/".format(self.model_name),
                )

            self.earlystopper(epoch_train_loss)
            if self.earlystopper.early_stop:
                logger.info("Early stopping triggered")
                # save the trained model weights for a final time
                break
            elif self.schedulerLR is not None:
                self.schedulerLR.step()

        # save the trained model weights for a final time
        self.save_model(epoch)
        if save_plots:
            self.save_plots()

    def evaluate(self, data_loader):
        data_iterator = iter(data_loader)
        self.model.eval()
        val_loss = 0
        with torch.no_grad():
            for b, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                y = batch[1].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                loss = self.model.compute_loss(outs, y)

                val_loss += loss.item()

                del outs, x, loss, y

            val_metrics_dict = self.model.get_metrics()
            self.model.reset_metrics()

            for k, v in val_metrics_dict.items():
                if "val_" + k not in self.history.keys():
                    self.history["val_" + k] = []
                self.history["val_" + k].append(torch.tensor(v).mean().item())

            del val_metrics_dict


    def inference_attn(self, data_loader, load_weights_path, model_dir, save_attn=False):
        if load_weights_path is not None:
            state_dict = torch.load(load_weights_path, weights_only=True)
            epoch = state_dict["epoch"]
            print(f"Loading pre-trained model weights from best epoch {epoch}")
            self.model.load_state_dict(state_dict["model_state_dict"])
            del epoch

        save_dir = os.path.join(model_dir, "attention")
        os.makedirs(save_dir, exist_ok=True)

        data_iterator = iter(data_loader)
        self.model.eval()
        results = {"Batch": [], "Sample": [], "Preds": [], "GT": []}
        acc, acc_t = 0, []
        blocks = self.model.encoder.enc_layers
        with torch.no_grad():
            for b, batch in enumerate(data_iterator):
                attention = []
                x = batch[0].to(device)
                y = batch[1].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①

                preds = outs[:, 0, :].argmax(-1)
                acc += (preds == y).cpu().numpy().mean()
                acc_t.append((preds == y).cpu().numpy().mean())
                # print((preds == y).cpu().numpy().mean())
                # #print(torch.nn.functional.softmax(outs[:, 0, :], dim=1))
                # print(preds)
                # print(y)

                if save_attn:
                    # Get and save attention
                    for blk in blocks:
                        attn = blk.mha.get_attn()  # (batch_size, heads, seq_len, seq_len)
                        attention.append(attn)  # we are not using CLS token anymore
                        blk.mha.reset_attn()

                    print(f"Saving attn for batch {b}")
                    layers_attn_stack = torch.cat(
                        [layer_attn.unsqueeze(0) for layer_attn in attention]
                    )  # [n_layers, bs, heads, seq_len, seq_len]
                    torch.save(layers_attn_stack, os.path.join(save_dir, f"batch_{b}.pt"))

                    #print(layers_attn_stack.shape, outs.shape, preds.shape, y.shape)
                    del attn, blk, attention

                del outs, x
                torch.cuda.empty_cache()

                for i in range(preds.shape[0]):
                    results["Batch"].append(b)
                    results["Sample"].append(i)
                    results["Preds"].append(preds[i].item())
                    results["GT"].append(y[i].item())
                
                # if b > 10:
                #     break
        
        # save metadata
        df = pd.DataFrame(results)
        df.to_excel(
            os.path.join(
                save_dir,
                f"metaresults.xlsx",
            ),
            index=True,
        )
        print(b)
        print(f"Average Acc={acc/(b+1)}, {torch.tensor(acc_t).mean().item()}")



    def get_attn(self, sample, load_weights_path):
        if load_weights_path is not None:
            state_dict = torch.load(load_weights_path, weights_only=True)
            epoch = state_dict["epoch"]
            print(f"Loading pre-trained model weights from best epoch {epoch}")
            self.model.load_state_dict(state_dict["model_state_dict"])
            del epoch

        self.model.eval()
        blocks = self.model.encoder.enc_layers
        with torch.no_grad():
            attention = []
            x = sample.unsqueeze(0).to(device) #batch_size=1
            #y = sample[1].unsqueeze(0).to(device)

            # print("LEARNING RATE: ", optimizer._rate)
            outs = self.model(x)  # ①
            
            # Get and save attention
            for blk in blocks:
                attn = blk.mha.get_attn()  # (batch_size, heads, seq_len, seq_len)
                attention.append(attn)  # we are not using CLS token anymore
                blk.mha.reset_attn()

            layers_attn_stack = torch.cat(
                [layer_attn for layer_attn in attention]
            )  # [n_layers, heads, seq_len, seq_len]

            print(f"X shape {x.shape}, outs shape {outs.shape}, attn shape {attn.shape}, stacked attns {layers_attn_stack.shape}")

            #print(layers_attn_stack.shape, outs.shape, preds.shape, y.shape)
            del attn, blk

            del outs, x
            torch.cuda.empty_cache()
        return layers_attn_stack
        