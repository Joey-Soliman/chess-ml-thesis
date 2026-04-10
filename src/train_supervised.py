import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import chess

from dataset import ChessDataset
from model import ChessCNN


def load_num_moves():
    with open("data/processed/move_to_idx.json", "r") as f:
        move_to_idx = json.load(f)
    return len(move_to_idx)


def top_k_accuracy(logits, targets, k=3):
    """
    Compute top-k accuracy.
    """
    top_k = torch.topk(logits, k=k, dim=1).indices
    correct = top_k.eq(targets.view(-1, 1)).sum().item()
    return correct


def load_idx_to_move():
    with open("data/processed/idx_to_move.json", "r") as f:
        idx_to_move = json.load(f)
    return idx_to_move


def legality_rate(logits, fens, idx_to_move):
    preds = torch.argmax(logits, dim=1).cpu().tolist()
    legal_count = 0

    for pred_idx, fen in zip(preds, fens):
        move_uci = idx_to_move[str(pred_idx)]
        board = chess.Board(fen)
        move = chess.Move.from_uci(move_uci)

        if move in board.legal_moves:
            legal_count += 1

    return legal_count


def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_top3 = 0
    total_samples = 0
    total_legal = 0
    idx_to_move = load_idx_to_move()

    with torch.no_grad():
        for x, y, fens in dataloader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)

            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == y).sum().item()
            total_top3 += top_k_accuracy(logits, y, k=3)
            total_samples += x.size(0)

            total_legal += legality_rate(logits, fens, idx_to_move)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    top3_acc = total_top3 / total_samples
    legal_rate = total_legal / total_samples
    
    return avg_loss, accuracy, top3_acc, legal_rate


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset = ChessDataset(
        pgn_path="data/filtered/lichess_2026_02_elo2000plus.pgn",
        max_games=2000
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    num_moves = load_num_moves()
    model = ChessCNN(num_moves=num_moves).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 3

    for epoch in range(num_epochs):
        model.train()

        running_loss = 0.0
        total_correct = 0
        total_top3 = 0
        total_samples = 0

        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == y).sum().item()
            total_top3 += top_k_accuracy(logits, y, k=3)
            total_samples += x.size(0)

        train_loss = running_loss / total_samples
        train_acc = total_correct / total_samples
        train_top3 = total_top3 / total_samples

        val_loss, val_acc, val_top3, val_legal = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train Top-3: {train_top3:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f} | Val   Top-3: {val_top3:.4f} | Val Legal: {val_legal:.4f}")

    torch.save(model.state_dict(), "models/supervised_2000games_feb2026_v8.pt")
    print("Saved model to models/supervised_2000games_feb2026_v8.pt")


if __name__ == "__main__":
    train()