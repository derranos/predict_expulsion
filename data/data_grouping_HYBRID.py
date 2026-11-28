from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path('./data/processed_data/hybrid')
STATIC_SCALE_COLUMNS = [
    'highest_education',
    'imd_band',
    'age_band',
    'num_of_prev_attempts',
    'studied_credits',
    'date_registration',
    'final_score',
    'avg_score',
    'assessment_type_CMA',
    'assessment_type_TMA',
    'module_presentation_length',
    'clicks_collaboration',
    'clicks_content',
    'clicks_discussions',
    'clicks_interactive',
    'clicks_navigation',
    'clicks_tests',
]


def scale_sequences(x_train, x_val, x_test):
    scaler = StandardScaler()
    train_shape = x_train.shape
    x_train = scaler.fit_transform(
        x_train.reshape(-1, x_train.shape[-1])
    ).reshape(train_shape)
    x_val = scaler.transform(
        x_val.reshape(-1, x_val.shape[-1])
    ).reshape(x_val.shape)
    x_test = scaler.transform(
        x_test.reshape(-1, x_test.shape[-1])
    ).reshape(x_test.shape)
    return x_train, x_val, x_test


def main():
    with np.load(DATA_DIR / 'hybrid_all.npz', allow_pickle=False) as data:
        x_seq = data['X_seq']
        x_static = data['X_static']
        y = data['y']
        groups = data['key_id_student']
        static_columns = data['static_columns'].tolist()

    splitter = StratifiedGroupKFold(
        n_splits=20,
        shuffle=True,
        random_state=42,
    )
    folds = list(splitter.split(x_static, y, groups))
    test_indices = np.concatenate([fold[1] for fold in folds[:3]])
    val_indices = np.concatenate([fold[1] for fold in folds[3:6]])
    train_indices = np.concatenate([fold[1] for fold in folds[6:]])

    train_groups = set(groups[train_indices])
    val_groups = set(groups[val_indices])
    test_groups = set(groups[test_indices])
    if (
        train_groups & val_groups
        or train_groups & test_groups
        or val_groups & test_groups
    ):
        raise ValueError('Студент попал сразу в несколько выборок.')

    x_seq_train, x_seq_val, x_seq_test = scale_sequences(
        x_seq[train_indices].copy(),
        x_seq[val_indices].copy(),
        x_seq[test_indices].copy(),
    )

    scale_indices = [
        static_columns.index(column)
        for column in STATIC_SCALE_COLUMNS
    ]
    scaler = StandardScaler()
    x_static_train = x_static[train_indices].copy()
    x_static_val = x_static[val_indices].copy()
    x_static_test = x_static[test_indices].copy()
    x_static_train[:, scale_indices] = scaler.fit_transform(
        x_static_train[:, scale_indices]
    )
    x_static_val[:, scale_indices] = scaler.transform(
        x_static_val[:, scale_indices]
    )
    x_static_test[:, scale_indices] = scaler.transform(
        x_static_test[:, scale_indices]
    )

    splits = {
        'train': (x_seq_train, x_static_train, y[train_indices]),
        'val': (x_seq_val, x_static_val, y[val_indices]),
        'test': (x_seq_test, x_static_test, y[test_indices]),
    }
    for name, (seq, static, labels) in splits.items():
        np.savez_compressed(
            DATA_DIR / f'{name}.npz',
            X_seq=seq,
            X_static=static,
            y=labels,
        )
        class_counts = np.bincount(labels, minlength=2)
        class_percentages = class_counts / len(labels) * 100
        print(f'{name}: {len(labels)} записей')
        print(f'  классы: {class_counts.tolist()}')
        print(f'  баланс классов (%): {np.round(class_percentages, 2).tolist()}')


if __name__ == '__main__':
    main()
