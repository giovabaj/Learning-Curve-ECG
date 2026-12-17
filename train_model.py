import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler as LRScheduler
import numpy as np
from early_stopping import EarlyStopping
from sklearn.metrics import roc_auc_score
from os.path import join


def train_single_epoch(model: nn.Module, train_loader: DataLoader, loss: nn.Module, optimizer: Optimizer, device: str):
    """
    Train model for a single epoch
    :param model: The model to be trained.
    :param train_loader: DataLoader with training data.
    :param loss: Loss function.
    :param optimizer: Optimizer for updating model parameters.
    :param device: Device to run the training on (e.g., "cpu" or "cuda").
    :return: (1) Average loss over the epoch (2) ROC-AUC score computed from the true and predicted values.
    """
    losses = []
    y_true_all = []
    y_scores_all = []
    model.train()
    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()

        y_scores = model(x)[:, 0]

        y_true_all += y.cpu().detach().numpy().tolist()
        y_scores_all += y_scores.cpu().detach().numpy().tolist()

        l = loss(y_scores, y)
        losses.append(l.item())
        l.backward()
        optimizer.step()
    return np.mean(np.array(losses)), roc_auc_score(y_true_all, y_scores_all)


def validation_single_epoch(model: nn.Module, validation_loader: DataLoader, loss: nn.Module, device: str):
    """
    Evaluates the model for a single epoch on the validation dataset.
    :param model: The model to be evaluated.
    :param validation_loader: DataLoader for the validation data.
    :param loss: Loss function.
    :param device: Device to run the evaluation on (e.g., "cpu" or "cuda").
    :return: (1) Average loss of the validation set (2) ROC-AUC score computed from the true and predicted values.
    """
    losses = []
    model.eval()
    y_true = []
    y_score = []
    for x, y in validation_loader:
        x = x.to(device)
        y = y.to(device)
        with torch.no_grad():
            y_score_temp = model(x)[:, 0]
            l = loss(y_score_temp, y)
            y_temp = y.to('cpu').numpy().tolist()
            y_score_temp = y_score_temp.to('cpu').numpy().tolist()
            y_true += y_temp
            y_score += y_score_temp
        losses.append(l.item())
    return np.mean(np.array(losses)), roc_auc_score(np.array(y_true), np.array(y_score))


def train_model(model: nn.Module, train_loader: DataLoader, validation_loader: DataLoader, loss: nn.Module,
                optimizer: Optimizer, device: str, scheduler: LRScheduler = None, num_epochs: int = 50,
                path_res: str = 'train_out/', patience: int = 5, min_train_auc: float = 0.0,
                patience_rules: dict = None):
    """
    Trains a model over multiple epochs with early stopping and optional learning rate scheduling.
    :param model: The model to be trained.
    :param train_loader: DataLoader for the training data.
    :param validation_loader: DataLoader for the validation data.
    :param loss: Loss function to optimize.
    :param optimizer: Optimizer for updating model parameters.
    :param device: Device to run the training on (e.g., "cpu" or "cuda").
    :param scheduler: Learning rate scheduler. Defaults to None.
    :param num_epochs: Maximum number of training epochs. Defaults to 50.
    :param path_res: Path to save training results and the best model. Defaults to 'train_out/'.
    :param patience: Number of epochs to wait for improvement before early stopping. Defaults to 5.
    :param min_train_auc: Early stopping (checkpoint selection and patience) starts at the first epoch with a
        training AUC of at least this value, so that a model that has not learned the training set yet cannot be
        selected. If it is never reached, the model of the last epoch is used. Defaults to 0 (always active).
    :param patience_rules: Dictionary {validation AUC: patience}. When the validation AUC of an epoch exceeds one of the
        values, the patience is reduced to the corresponding number of epochs. Defaults to {0.9: 50}.
    :return: The trained model with the best validation performance (nn.Module).
    """
    patience_rules = {0.9: 50} if patience_rules is None else patience_rules
    model.to(device)
    # initialize arrays
    train_losses = np.ones(num_epochs) * np.inf
    validation_losses = np.ones(num_epochs) * np.inf
    train_auc = np.ones(num_epochs) * np.inf
    validation_auc = np.ones(num_epochs) * np.inf

    path_checkpoints = join(path_res, 'checkpoint.pt')
    early_stopper = EarlyStopping(patience=patience, verbose=True, path=path_checkpoints)
    early_stopping_active = False
    for i in range(0, num_epochs):
        model.train()
        train_losses[i], train_auc[i] = train_single_epoch(model, train_loader, loss, optimizer, device)
        validation_losses[i], validation_auc[i] = validation_single_epoch(model, validation_loader, loss, device)
        print(f"Epoch {i + 1} completed. Training auc: {train_auc[i]}, Validation auc: {validation_auc[i]}")
        if not early_stopping_active and train_auc[i] >= min_train_auc:
            early_stopping_active = True
            print(f"Training AUC >= {min_train_auc}: early stopping active")
        if early_stopping_active:
            early_stopper(-validation_auc[i], model)
        new_patience = min([p for auc, p in patience_rules.items() if validation_auc[i] > auc], default=patience)
        if new_patience < early_stopper.patience:
            print(f"Patience set to {new_patience}")
            early_stopper.patience = new_patience
        if early_stopper.early_stop:
            print("Early stopping")
            break
        if scheduler is not None:
            scheduler.step()
            print(optimizer.param_groups[0]["lr"])

    if not early_stopping_active:  # the training AUC never reached min_train_auc: keep the last epoch
        print(f"Training AUC never reached {min_train_auc}: using the model of the last epoch")
        torch.save(model.state_dict(), path_checkpoints)
    model.load_state_dict(torch.load(path_checkpoints))
    torch.save(model.state_dict(), join(path_res, "best_model.pt"))
    np.save(join(path_res, "train_losses"), train_losses)
    np.save(join(path_res, "val_losses"), validation_losses)
    np.save(join(path_res, "train_auc"), train_auc)
    np.save(join(path_res, "val_auc"), validation_auc)
    return model


def model_predictions(model: nn.Module, device: str, dataloader: DataLoader):
    """
    Makes predictions from a trained model.
    :param model: torch model to make predictions
    :param device: device to be used
    :param dataloader: torch DataLoader
    :return: predictions and true labels
    """
    model.eval()  # evaluation mode
    model.to(device)  # putting model on device
    y_pred = []  # list with predictions of each batch
    y_true = []
    with torch.no_grad():
        for ecg, y in dataloader:
            ecg = ecg.to(device)
            y_pred.append(model(ecg))
            y_true.append(y)

    y_pred = torch.cat(y_pred)
    y_true = torch.cat(y_true)
    # y_pred = softmax(y_pred, dim=1)
    return y_pred.cpu().numpy(), y_true.cpu().numpy()
