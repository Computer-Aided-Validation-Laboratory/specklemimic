from pathlib import Path

import postprocess
import torch
from speckledataset import SpeckleDataset
from torch.utils.data import DataLoader

import deepinv as dinv

#Dataset rendered by datasetgen (paths relative to src/direconstructor).
OUT = Path(__file__).resolve().parent.parent / "out"
DATA = OUT / "set1"
#Checkpoints and logs (deepinv's default is the launch folder); each run gets a timestamped subfolder.
RUNS = OUT / "deepinv_runs"


class L1SSIM(torch.nn.Module):
    """
    L1 + (1 - SSIM), per image. One module rather than two SupLoss entries, because deepinv keys the
    loss history by class name and two SupLoss entries would share one history.
    """

    def __init__(self, ssim_weight=1.0):
        super().__init__()
        self.l1 = dinv.metric.MAE()
        self.ssim = dinv.metric.SSIM(train_loss=True)   #train_loss: returns 1 - SSIM, lower is better.
        self.ssim_weight = ssim_weight

    def forward(self, x_net, x):
        return self.l1(x_net, x) + self.ssim_weight * self.ssim(x_net, x)


LOSSES = {"mse": dinv.metric.MSE, "l1ssim": L1SSIM}


def main(name="default", data=DATA, epochs=25, lr=1e-3, batch_size=2, channels=(48, 96, 192),
         amp=True, loss="l1ssim"):
    """
    One train + test run, saved in RUNS/<name>/<timestamp>/. Returns dinv.test's metrics dict.

    channels: UNet width per stage; its length is the number of stages (scales).
    amp:      mixed precision (float16) for the training steps; eval and test stay float32.
    loss:     training loss, a key of LOSSES ("mse" or "l1ssim").
    """
    device = dinv.utils.get_device()

    data = Path(data)
    train_set = SpeckleDataset(data / "train")
    test_seen = SpeckleDataset(data / "test", mutation="A")    #Distortions also used in training.
    test_unseen = SpeckleDataset(data / "test", mutation="B")  #Held-out distortions.
    dinv.datasets.check_dataset(train_set)
    print(f"train {len(train_set)}, test seen {len(test_seen)}, test unseen {len(test_unseen)} pairs")

    #Pure data driven: no forward model. Identity physics only satisfies deepinv's API; the
    #"no learning" baseline dinv.test reports is then A_adjoint(y) = y, i.e. the distorted input itself.
    physics = dinv.physics.LinearPhysics(A=lambda x: x, A_adjoint=lambda y: y)

    #Direct mode: x_hat = net(y).
    model = dinv.models.ArtifactRemoval(
        dinv.models.UNet(in_channels=1, out_channels=1, channels_per_scale=list(channels), batch_norm=True),
        mode="direct"
    ).to(device)

    #Train Model
    trainer = dinv.Trainer(
        model = model,
        physics = physics,
        optimizer = torch.optim.Adam(model.parameters(), lr = lr),
        #shuffle: the manifest lists each truth's variants together; pin_memory: faster GPU copies.
        train_dataloader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4,
                                      persistent_workers=False, pin_memory=True),
        eval_dataloader = DataLoader(test_seen, batch_size=batch_size, pin_memory=True),
        epochs = epochs,
        losses = dinv.loss.SupLoss(metric = LOSSES[loss]()),
        metrics = dinv.metric.PSNR(),
        device = device,
        mixed_precision = amp,
        plot_images = False,
        show_progress_bar = True,
        freq_update_progress_bar = 20,
        save_path = RUNS / name
    )

    _ = trainer.train()

    metrics = dinv.test(
        model,
        DataLoader(test_unseen, batch_size=4),
        physics,
        metrics=[dinv.metric.PSNR(), dinv.metric.SSIM(), dinv.metric.MSE()],
        device=device,
        save_folder=trainer.save_path,  #Same timestamped folder as the training run.
    )

    #Plots and per-image statistics, in the same timestamped folder.
    postprocess.report(trainer, model, {"seen": test_seen, "unseen": test_unseen},
                       physics, device, trainer.save_path)
    return metrics


#Required on Windows: DataLoader workers re-import this file, and must not rerun the training.
if __name__ == "__main__":
    #One entry per run; keys override main()'s defaults.
    RUN_LIST = [
        {"name": "default"},
        #{"name": "mse", "loss": "mse"},
        #{"name": "lr3e-4", "lr": 3e-4},
        #{"name": "wide", "channels": (64, 128, 256), "amp": False},   #The previous default.
        #{"name": "scales4", "channels": (32, 64, 128, 256), "epochs": 10},
    ]
    results = {run["name"]: main(**run) for run in RUN_LIST}
    for name, metrics in results.items():
        print(name, metrics)
