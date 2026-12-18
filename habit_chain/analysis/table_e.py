"""Full lists of between-type comparisons (Appendix E, Tables E.1 and E.2) as CSV files.

Table E.1: all 120 comparisons of factor SHAP values (types_cmp.py output for the Transformer, with the BiLSTM
replication). Table E.2: all 81 comparisons of log-based indicators (behav.py output).

Usage (inside a run directory, after types_cmp.py tr, types_cmp.py bilstm and behav.py): python table_e.py
Outputs: table_E1.csv, table_E2.csv
"""
import pandas as pd

TEST = {'baseline': 'Preintervention level', 'change wk1': 'Change, week 1', 'change wk2': 'Change, week 2', 'change wk3': 'Change, week 3'}
FAC = {'functional': 'Functional use', 'sns': 'SNS chain', 'content': 'Content chain', 'game': 'Game chain', 'screen': 'Screen checks'}
CON = {'sustained - fading': 'Sustained - transient', 'sustained - nonresponder': 'Sustained - non-responder',
       'fading - nonresponder': 'Transient - non-responder'}
SC = {'all hours': 'All hours', 'evening 18-23': 'Evening (18-23 h)'}
IND = {'min_per_app_session': 'Minutes per app session', 'functional_share': 'Functional share of use',
       'immersive_chain_per_h': 'Immersive-chain transitions per hour of use',
       'content_to_sns_per_h': 'Content -> SNS transitions per hour of use',
       'msg_to_sns_per_h': 'Messaging -> SNS transitions per hour of use', 'game_share': 'Game share of use',
       'content_share': 'Content share of use', 'sns_share': 'SNS share of use',
       'evening_immersive_share': 'Evening (18-23 h) immersive share of use'}

d = pd.read_csv('type_tests_tr.csv'); b = pd.read_csv('type_tests_bilstm.csv')
m = d.merge(b, on=['scope', 'test', 'group', 'contrast'], suffixes=('', '_bilstm'))
assert len(m) == 120
order = [m.scope.map(list(SC).index), m.test.map(list(TEST).index), m.group.map(list(FAC).index), m.contrast.map(list(CON).index)]
m = m.assign(o1=order[0], o2=order[1], o3=order[2], o4=order[3]).sort_values(['o1', 'o2', 'o3', 'o4'])
E1 = pd.DataFrame({'Hours': m.scope.map(SC), 'Comparison': m.test.map(TEST), 'Factor': m.group.map(FAC),
                   'Contrast': m.contrast.map(CON), 'Difference (min)': m.diff_min.round(2), 'p (permutation)': m.p_perm.round(3),
                   'q (FDR)': m.q_fdr.round(3), 'BiLSTM difference': m.diff_min_bilstm.round(2), 'BiLSTM p': m.p_perm_bilstm.round(3)})
E1.to_csv('table_E1.csv', index=False)

d = pd.read_csv('behav_tests.csv')
assert len(d) == 81
d = d.assign(o1=d.indicator.map(list(IND).index), o2=d.test.map(list(TEST).index), o3=d.contrast.map(list(CON).index))
d = d.sort_values(['o1', 'o2', 'o3'])
E2 = pd.DataFrame({'Indicator': d.indicator.map(IND), 'Comparison': d.test.map(TEST), 'Contrast': d.contrast.map(CON),
                   'Difference': d['diff'], 'p (permutation)': d.p.round(3), 'q (FDR)': d.q.round(3)})
E2.to_csv('table_E2.csv', index=False)
print(len(E1), 'rows -> table_E1.csv;', len(E2), 'rows -> table_E2.csv')
