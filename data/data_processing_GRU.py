from pathlib import Path

import pandas as pd


KEY_COLUMNS = ['code_module', 'code_presentation', 'id_student']
ACTIVITY_COLUMNS = [
    'collaboration',
    'content',
    'discussions',
    'interactive',
    'navigation',
    'tests',
]
SEQUENCE_COLUMNS = ACTIVITY_COLUMNS + [
    'submitted_today',
    'score_today',
    'weight_today',
    'tma_count',
    'cma_count',
]


def build_gru_dataset(save=True):
    student_vle = pd.read_csv('./data/raw_data/studentVle.csv')
    mask = (student_vle['date'] < 28) & (student_vle['date'] >= 0)
    student_vle = student_vle[mask]

    vle = pd.read_csv('./data/raw_data/vle.csv')
    vle.drop(columns=['week_from', 'week_to'], inplace=True)
    resource_groups = {
        'oucontent': 'content',
        'resource': 'content',
        'subpage': 'content',
        'page': 'content',
        'url': 'content',
        'htmlactivity': 'content',
        'sharedsubpage': 'content',
        'folder': 'content',
        'quiz': 'tests',
        'externalquiz': 'tests',
        'questionnaire': 'tests',
        'forumng': 'discussions',
        'ouwiki': 'collaboration',
        'oucollaborate': 'collaboration',
        'ouelluminate': 'collaboration',
        'homepage': 'navigation',
        'glossary': 'navigation',
        'dualpane': 'navigation',
        'dataplus': 'interactive',
        'repeatactivity': 'interactive',
    }
    vle['activity_type'] = vle['activity_type'].map(resource_groups)
    student_vle = student_vle.merge(
        vle,
        on=['id_site', 'code_module', 'code_presentation'],
        how='left',
    )
    student_vle.drop(columns=['id_site'], inplace=True)
    student_vle['sum_click'] = student_vle['sum_click'].apply(
        lambda value: int(value) if value != '?' else 0
    )
    student_vle = student_vle.groupby(
        KEY_COLUMNS + ['activity_type', 'date']
    ).agg({'sum_click': 'sum'}).reset_index()

    student_assessment = pd.read_csv(
        './data/raw_data/studentAssessment.csv'
    )
    mask = (
        (student_assessment['date_submitted'] < 28)
        & (student_assessment['date_submitted'] >= 0)
    )
    student_assessment = student_assessment[mask]
    assessments = pd.read_csv('./data/raw_data/assessments.csv')
    student_assessment = student_assessment.merge(
        assessments,
        on='id_assessment',
        how='left',
    )
    student_assessment.drop(columns=['id_assessment', 'date'], inplace=True)
    student_assessment['assessment_type'] = student_assessment[
        'assessment_type'
    ].map({'TMA': 0, 'CMA': 1})
    student_assessment['score'] = student_assessment['score'].apply(
        lambda value: int(value) if value != '?' else 0
    )
    daily = (
        student_assessment.groupby(
            KEY_COLUMNS + ['date_submitted']
        )
        .agg(
            submitted_today=('score', 'count'),
            score_today=('score', 'sum'),
            weight_today=('weight', 'sum'),
            tma_count=('assessment_type', lambda values: (values == 0).sum()),
            cma_count=('assessment_type', lambda values: (values == 1).sum()),
        )
        .reset_index()
        .fillna(0)
    )
    wide_student_vle = student_vle.pivot_table(
        index=KEY_COLUMNS + ['date'],
        columns='activity_type',
        values='sum_click',
        aggfunc='sum',
        fill_value=0,
    ).reset_index()

    student_info = pd.read_csv('./data/raw_data/studentInfo.csv')
    student_info['final_result'] = student_info['final_result'].apply(
        lambda value: int(value in ('Withdrawn', 'Fail'))
    )
    registration = pd.read_csv('./data/raw_data/studentRegistration.csv')
    registration['unreg_day'] = pd.to_numeric(
        registration['date_unregistration'],
        errors='coerce',
    )
    unregistered = registration[
        registration['unreg_day'] < 28
    ][KEY_COLUMNS].drop_duplicates()
    mask = student_info[KEY_COLUMNS].apply(tuple, axis=1).isin(
        unregistered[KEY_COLUMNS].apply(tuple, axis=1)
    )
    student_info = student_info.loc[~mask, :]

    all_days = range(28)
    students = student_info[KEY_COLUMNS].drop_duplicates()
    student_info = student_info[KEY_COLUMNS + ['final_result']].drop_duplicates()
    full_grid = students.merge(
        pd.DataFrame({'date': all_days}),
        how='cross',
    )
    history = (
        full_grid
        .merge(wide_student_vle, on=KEY_COLUMNS + ['date'], how='left')
        .fillna({column: 0 for column in ACTIVITY_COLUMNS})
        .astype({column: 'int32' for column in ACTIVITY_COLUMNS})
        .sort_values(KEY_COLUMNS + ['date'])
        .reset_index(drop=True)
    )
    history = (
        history.merge(
            daily,
            left_on=KEY_COLUMNS + ['date'],
            right_on=KEY_COLUMNS + ['date_submitted'],
            how='left',
        )
        .fillna(0)
        .drop(columns=['date_submitted'])
    )
    mask = history[KEY_COLUMNS].apply(tuple, axis=1).isin(
        unregistered[KEY_COLUMNS].apply(tuple, axis=1)
    )
    history = history.loc[~mask, :]

    if save:
        output_dir = Path('./data/processed_data/gru')
        output_dir.mkdir(parents=True, exist_ok=True)
        student_info.to_csv(output_dir / 'studentInfo_GRU.csv', index=False)
        history.to_csv(output_dir / 'history.csv', index=False)

    return student_info, history


if __name__ == '__main__':
    build_gru_dataset()
