from pathlib import Path

import numpy as np

from data_processing_GRU import SEQUENCE_COLUMNS, build_gru_dataset
from data_processing_MLP import build_mlp_dataset


KEY_COLUMNS = [
    'key_code_module',
    'key_code_presentation',
    'key_id_student',
]
OUTPUT_DIR = Path('./data/processed_data/hybrid')


def build_hybrid_dataset():
    static = build_mlp_dataset(save=False, keep_keys=True)
    gru_students, history = build_gru_dataset(save=False)
    gru_keys = gru_students.rename(
        columns={
            'code_module': 'key_code_module',
            'code_presentation': 'key_code_presentation',
            'id_student': 'key_id_student',
        }
    )
    history = history.rename(
        columns={
            'code_module': 'key_code_module',
            'code_presentation': 'key_code_presentation',
            'id_student': 'key_id_student',
        }
    )

    students = static.merge(
        gru_keys[KEY_COLUMNS + ['final_result']],
        on=KEY_COLUMNS,
        how='inner',
        suffixes=('_mlp', '_gru'),
        validate='one_to_one',
    )
    if students.empty:
        raise ValueError('Нет студентов, общих для MLP и GRU.')
    if not (students['final_result_mlp'] == students['final_result_gru']).all():
        raise ValueError('Метки MLP и GRU не совпадают.')
    students['final_result'] = students['final_result_mlp']
    students = students.sort_values(KEY_COLUMNS).reset_index(drop=True)

    feature_columns = [
        column
        for column in static.columns
        if column not in KEY_COLUMNS + ['id_student', 'final_result']
    ]
    history = history.merge(
        students[KEY_COLUMNS],
        on=KEY_COLUMNS,
        how='inner',
        validate='many_to_one',
    ).sort_values(KEY_COLUMNS + ['date'])

    sequence_keys = []
    sequences = []
    for key, group in history.groupby(KEY_COLUMNS, sort=False):
        if len(group) != 28 or not np.array_equal(
            group['date'].to_numpy(),
            np.arange(28),
        ):
            raise ValueError(f'Некорректная история студента: {key}')
        sequence_keys.append(key)
        sequences.append(group[SEQUENCE_COLUMNS].to_numpy(dtype=np.float32))

    student_keys = list(
        students[KEY_COLUMNS].itertuples(index=False, name=None)
    )
    if sequence_keys != student_keys:
        raise ValueError('Порядок студентов в истории и признаках не совпадает.')

    x_seq = np.stack(sequences)
    x_static = students[feature_columns].to_numpy(dtype=np.float32)
    y = students['final_result'].to_numpy(dtype=np.int64)
    if x_seq.shape[1:] != (28, 11) or x_static.shape[1] != 40:
        raise ValueError('Размерность признаков не совпадает с архитектурой модели.')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_DIR / 'hybrid_all.npz',
        X_seq=x_seq,
        X_static=x_static,
        y=y,
        key_code_module=students['key_code_module'].to_numpy(dtype=str),
        key_code_presentation=students[
            'key_code_presentation'
        ].to_numpy(dtype=str),
        key_id_student=students['key_id_student'].to_numpy(dtype=np.int64),
        static_columns=np.array(feature_columns),
    )
    print(f'Сохранено записей: {len(y)}')
    print(f'Набор данных: {OUTPUT_DIR / "hybrid_all.npz"}')


if __name__ == '__main__':
    build_hybrid_dataset()
