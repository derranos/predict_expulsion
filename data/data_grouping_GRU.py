import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    'collaboration',
    'content',
    'discussions',
    'interactive',
    'navigation',
    'tests',
    'submitted_today',
    'score_today',
    'weight_today',
    'tma_count',
    'cma_count',
]
KEY_COLUMNS = ['code_module', 'code_presentation', 'id_student']
OUTPUT_DIR = './data/processed_data/gru'


history = pd.read_csv(f'{OUTPUT_DIR}/history.csv')
student_info = pd.read_csv(f'{OUTPUT_DIR}/studentInfo_GRU.csv')

sequences = (
    history
    .sort_values(KEY_COLUMNS + ['date'])
    .groupby(KEY_COLUMNS, sort=False)[FEATURE_COLUMNS]
    .apply(lambda group: group.to_numpy(dtype=np.float32))
)

labels = student_info.set_index(KEY_COLUMNS)['final_result']
labels = labels.reindex(sequences.index)

X = np.stack(sequences.to_numpy()).astype(np.float32, copy=False)
y = labels.to_numpy(dtype=np.int64)
groups = np.array([key[2] for key in sequences.index], dtype=np.int64)

splitter = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=42,
)
folds = list(splitter.split(X, y, groups))

test_indices = np.concatenate([folds[index][1] for index in range(3)])
val_indices = np.concatenate([folds[index][1] for index in range(3, 6)])
train_indices = np.concatenate([folds[index][1] for index in range(6, 20)])

X_train = X[train_indices]
y_train = y[train_indices]
X_val = X[val_indices]
y_val = y[val_indices]
X_test = X[test_indices]
y_test = y[test_indices]

train_groups = set(groups[train_indices])
val_groups = set(groups[val_indices])
test_groups = set(groups[test_indices])
assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

scaler = StandardScaler()
train_shape = X_train.shape
X_train = scaler.fit_transform(
    X_train.reshape(-1, len(FEATURE_COLUMNS))
).reshape(train_shape)

val_shape = X_val.shape
X_val = scaler.transform(
    X_val.reshape(-1, len(FEATURE_COLUMNS))
).reshape(val_shape)

test_shape = X_test.shape
X_test = scaler.transform(
    X_test.reshape(-1, len(FEATURE_COLUMNS))
).reshape(test_shape)

np.save(f'{OUTPUT_DIR}/X_train.npy', X_train)
np.save(f'{OUTPUT_DIR}/X_val.npy', X_val)
np.save(f'{OUTPUT_DIR}/X_test.npy', X_test)
np.save(f'{OUTPUT_DIR}/y_train.npy', y_train)
np.save(f'{OUTPUT_DIR}/y_val.npy', y_val)
np.save(f'{OUTPUT_DIR}/y_test.npy', y_test)

for name, labels_split in (
    ('train', y_train),
    ('val', y_val),
    ('test', y_test),
):
    class_counts = np.bincount(labels_split, minlength=2)
    class_percentages = class_counts / len(labels_split) * 100
    print(f'{name}: {len(labels_split)} последовательностей')
    print(f'  классы: {class_counts.tolist()}')
    print(f'  баланс классов (%): {np.round(class_percentages, 2).tolist()}')
