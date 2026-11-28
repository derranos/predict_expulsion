import torch
import torch.nn as nn
import optuna
import copy

class HYBRID(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [
            nn.Linear(40, 256), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.5)
        ]
        self.mlp = nn.Sequential(*layers)
        self.gru = nn.GRU(11, 64, 2, batch_first=True, dropout=0.5)
        self.head = nn.Sequential(
            nn.Linear(320, 32),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(32, 2),
        )
    def forward(self, x_seq, x_static):
        _, h_n = self.gru(x_seq)
        feat_static = self.mlp(x_static)
        logits = self.head(torch.cat([h_n[-1], feat_static], dim = 1))
        return logits

def train_model(model, train_loader, val_loader, epochs, lr, device, trial = None):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    best_val_loss = float('inf')
    best_model_state = None
    counter = 0

    for epoch in range(epochs):
        model.train()
        for x_seq, x_static, y in train_loader:
            x_seq = x_seq.to(device)
            x_static = x_static.to(device)
            y = y.to(device)
            logits = model(x_seq, x_static)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x_seq, x_static, y in val_loader:
                x_seq = x_seq.to(device)
                x_static = x_static.to(device)
                y = y.to(device)
                logits = model(x_seq, x_static)
                loss = criterion(logits, y)
                val_loss += loss.item()
            val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_model_state = model.state_dict()
            best_val_loss = val_loss
            counter = 0
        else:
            counter += 1
            if counter >= 10:
                break

        if trial is not None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            
    model.load_state_dict(best_model_state)
    return model, best_val_loss
