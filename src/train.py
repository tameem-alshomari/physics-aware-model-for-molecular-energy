import torch
import torch.nn as nn

def train(model, train_loader, val_loader, epochs=50):
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.0005)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0005,
        weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3
    )
    loss_fn = nn.L1Loss()


    #  ADD THESE HERE
    best_val = float("inf")
    patience = 10
    counter = 0

    #  Normalize target (u0 index = 12)
    all_targets = []
    for batch in train_loader:
        all_targets.append(batch.y[:, 12])

    y_all = torch.cat(all_targets)
    y_mean = y_all.mean()
    y_std = y_all.std()

    print("Mean:", y_mean.item(), "Std:", y_std.item())

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in train_loader:
            pred = model(batch.x, batch.edge_index, batch.pos, batch.batch)

            target = batch.y[:, 12].view(-1, 1)
            target = (target - y_mean) / y_std

            loss = loss_fn(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        # Validation

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                pred = model(batch.x, batch.edge_index, batch.pos, batch.batch)

                target = batch.y[:, 12].view(-1, 1)
                target = (target - y_mean) / y_std

                val_loss += loss_fn(pred, target).item()

        val_loss = val_loss / len(val_loader)
        if val_loss < best_val:
            best_val = val_loss
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            print("Early stopping triggered")
            break
        scheduler.step(val_loss)    

        print(f"Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")