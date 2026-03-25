import torch.optim as optim


def get_scheduler(optimizer, use_scheduler=False, mode="max", factor=0.5, patience=2):
    if not use_scheduler:
        return None
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=mode,
        factor=factor,
        patience=patience,
    )
