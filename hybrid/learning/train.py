import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from hybrid.model.hybrid import HYBRID, train_model


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data' / 'processed_data' / 'hybrid'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 256
EPOCHS = 80
LEARNING_RATE = 0.001


def load_dataset(split: str) -> TensorDataset:
    dataset_path = DATA_DIR / f'{split}.npz'
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f'Файл {dataset_path} не найден. '
            'Сначала подготовьте гибридные данные и разделите их на train/val/test.'
        )

    with np.load(dataset_path, allow_pickle=False) as data:
        x_seq = data['X_seq'].astype(np.float32, copy=False)
        x_static = data['X_static'].astype(np.float32, copy=False)
        y = data['y'].astype(np.int64, copy=False)

    if x_seq.ndim != 3 or x_seq.shape[1:] != (28, 11):
        raise ValueError(
            f'Ожидалась форма X_seq = (N, 28, 11), получена {x_seq.shape}.'
        )
    if x_static.ndim != 2 or x_static.shape[1] != 40:
        raise ValueError(
            f'Ожидалась форма X_static = (N, 40), получена {x_static.shape}.'
        )
    if y.ndim != 1:
        raise ValueError(f'Ожидалась форма y = (N,), получена {y.shape}.')
    if not (len(x_seq) == len(x_static) == len(y)):
        raise ValueError(
            'Число последовательностей, статических признаков и меток не совпадает.'
        )
    if len(y) == 0:
        raise ValueError(f'Раздел {split!r} не содержит записей.')

    return TensorDataset(
        torch.from_numpy(x_seq),
        torch.from_numpy(x_static),
        torch.from_numpy(y),
    )


def evaluate(model, test_loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    labels_all = []
    risk_scores = []

    with torch.no_grad():
        for x_seq, x_static, labels in test_loader:
            x_seq = x_seq.to(DEVICE)
            x_static = x_static.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(x_seq, x_static)

            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
            labels_all.append(labels.cpu())
            risk_scores.append(torch.softmax(logits, dim=1)[:, 1].cpu())

    labels_all = torch.cat(labels_all)
    risk_scores = torch.cat(risk_scores)
    positive_count = labels_all.sum().item()
    negative_count = total - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError('Для ROC-AUC и PR-AUC в тестовой части нужны оба класса.')

    top_count = max(1, (total + 4) // 5)
    top_indices = torch.topk(risk_scores, k=top_count).indices
    recall_at_top_20 = labels_all[top_indices].sum().item() / positive_count

    labels_numpy = labels_all.numpy()
    scores_numpy = risk_scores.numpy()

    return {
        'test_loss': total_loss / total,
        'test_accuracy': correct / total,
        'test_roc_auc': roc_auc_score(labels_numpy, scores_numpy),
        'test_recall_at_top_20': recall_at_top_20,
    }


def main():
    print(f'Устройство: {DEVICE}')
    print('Загрузка данных')
    train_data = load_dataset('train')
    val_data = load_dataset('val')
    test_data = load_dataset('test')

    torch.manual_seed(42)
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

    print(f'Обучающих записей: {len(train_data)}')
    print(f'Проверочных записей: {len(val_data)}')
    print(f'Тестовых записей: {len(test_data)}')

    model = HYBRID()
    print('Обучение модели')
    model, val_loss = train_model(
        model,
        train_loader,
        val_loader,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        device=DEVICE,
    )

    print('Оценка на тестовой части')
    metrics = evaluate(model, test_loader)
    metrics['best_validation_loss'] = val_loss

    checkpoint_path = Path(__file__).with_name('hybrid_best.pth')
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'best_validation_loss': val_loss,
            **metrics,
            'batch_size': BATCH_SIZE,
            'epochs': EPOCHS,
            'learning_rate': LEARNING_RATE,
        },
        checkpoint_path,
    )

    metrics_path = Path(__file__).with_name('hybrid_metrics.json')
    with metrics_path.open('w', encoding='utf-8') as metrics_file:
        json.dump(
            {
                **metrics,
                'batch_size': BATCH_SIZE,
                'epochs': EPOCHS,
                'learning_rate': LEARNING_RATE,
            },
            metrics_file,
            ensure_ascii=False,
            indent=2,
        )

    print(f'Ошибка на тестовой части: {metrics["test_loss"]:.4f}')
    print(f'Точность на тестовой части: {metrics["test_accuracy"]:.4f}')
    print(f'ROC-AUC на тестовой части: {metrics["test_roc_auc"]:.4f}')
    print(f'PR-AUC на тестовой части: {metrics["test_pr_auc"]:.4f}')
    print(
        'Recall@Top20% на тестовой части: '
        f'{metrics["test_recall_at_top_20"]:.4f}'
    )
    print(f'Модель сохранена: {checkpoint_path}')
    print(f'Метрики сохранены: {metrics_path}')


if __name__ == '__main__':
    main()
