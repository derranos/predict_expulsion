import pandas as pd
student_vle = pd.read_csv('./data/raw_data/studentVle.csv')
mask = (student_vle['date'] < 28) & (student_vle['date'] >= 0) 
student_vle = student_vle[mask]
vle = pd.read_csv('./data/raw_data/vle.csv')
vle.drop(columns=['week_from', 'week_to'], inplace=True)
resource_groups = {
    # Контент
    'oucontent': 'content',
    'resource': 'content',
    'subpage': 'content',
    'page': 'content',
    'url': 'content',
    'htmlactivity': 'content',
    'sharedsubpage': 'content',
    'folder': 'content',
    # Тесты
    'quiz': 'tests',
    'externalquiz': 'tests',
    'questionnaire': 'tests',
    # Обсуждения
    'forumng': 'discussions',
    # Совместная работа
    'ouwiki': 'collaboration',
    'oucollaborate': 'collaboration',
    'ouelluminate': 'collaboration',
    # Навигация
    'homepage': 'navigation',
    'glossary': 'navigation',
    'dualpane': 'navigation',
    # Интерактив
    'dataplus': 'interactive',
    'repeatactivity': 'interactive',
}
vle['activity_type'] = vle['activity_type'].map(resource_groups)
student_vle = student_vle.merge(vle, on = ['id_site', 'code_module', 'code_presentation'], how = 'left')
student_vle.drop(columns=['id_site'], inplace=True)
student_vle['sum_click'] = student_vle['sum_click'].apply(lambda x: int(x) if x != '?' else 0)
student_vle = student_vle.groupby(['code_module', 'code_presentation', 'id_student', 'activity_type', 'date']).agg({
    'sum_click': 'sum',
}).reset_index()
studentAssessment = pd.read_csv('./data/raw_data/studentAssessment.csv')
mask = (studentAssessment['date_submitted'] < 28) & (studentAssessment['date_submitted'] >= 0)
studentAssessment = studentAssessment[mask]
assessments = pd.read_csv('./data/raw_data/assessments.csv')
studentAssessment = studentAssessment.merge(assessments, on = ['id_assessment'], how = 'left')
studentAssessment.drop(columns=['id_assessment', 'date' ], inplace=True)
studentAssessment['assessment_type'] = studentAssessment['assessment_type'].map({
    'TMA': 0,
    'CMA': 1,
})
studentAssessment['score'] = studentAssessment['score'].apply(lambda x: int(x) if x != '?' else 0)
daily = (studentAssessment.groupby(['code_module', 'code_presentation', 'id_student', 'date_submitted'])
    .agg(
        submitted_today=('score', 'count'),  
        score_today=('score', 'sum'),         
        weight_today=('weight', 'sum'),
        tma_count=('assessment_type', lambda x: (x == 0).sum()),
        cma_count=('assessment_type', lambda x: (x == 1).sum()),
    )
    .reset_index()
).fillna(0)
wide_student_vle = (student_vle.pivot_table(
    index=['code_module', 'code_presentation', 'id_student', 'date'],
    columns='activity_type',
    values='sum_click',
    aggfunc='sum',
    fill_value=0,
).reset_index())
student_info = pd.read_csv('./data/raw_data/studentInfo.csv')
student_info['final_result'] = student_info['final_result'].apply(
    lambda x: int(x == 'Withdrawn' or x == 'Fail')
)
reg = pd.read_csv('./data/raw_data/studentRegistration.csv')
reg['unreg_day'] = pd.to_numeric(reg['date_unregistration'], errors='coerce')

keys = ['code_module', 'code_presentation', 'id_student']
early = reg[reg['unreg_day'] < 28]
unreg = early[keys].drop_duplicates()
mask = student_info[keys].apply(tuple, axis=1).isin(unreg[keys].apply(tuple, axis=1))
student_info = student_info.loc[~mask, :]
activity_cols = ['collaboration', 'content', 'discussions',
                 'interactive', 'navigation', 'tests']
id_cols = ['code_module', 'code_presentation', 'id_student']

all_days = range(0, 28)

students = student_info[id_cols].drop_duplicates()
student_info = student_info[id_cols + ['final_result']].drop_duplicates()
student_info.to_csv('./data/processed_data/gru/studentInfo_GRU.csv', index=False)
full_grid = students.merge(pd.DataFrame({'date': all_days}), how='cross')
history = (
    full_grid
    .merge(wide_student_vle, on=id_cols + ['date'], how='left')
    .fillna({c: 0 for c in activity_cols})
    .astype({c: 'int32' for c in activity_cols})
    .sort_values(id_cols + ['date'])
    .reset_index(drop=True)
)
history = history.merge(daily, left_on=id_cols + ['date'], right_on=id_cols + ['date_submitted'], how='left').fillna(0).drop(columns=['date_submitted'])
mask = history[keys].apply(tuple, axis=1).isin(unreg[keys].apply(tuple, axis=1))
history = history.loc[~mask, :] 
history.to_csv('./data/processed_data/gru/history.csv', index=False)