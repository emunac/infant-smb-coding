"""
Step I2 - associations between hand movement and the other behavioral modalities (paper section
"Associations Between Movement and Other Behavioral Modalities", Supplementary Figure S1).

For each hand classification (automated magnitude S/M/L/XL, manual type PH/IR/RP/RS) and
each manually coded modality (face, gaze, voice):
    chi-square test of independence, Cramer's V, and adjusted standardized residuals
    (Haberman, 1973): r_ij = (O_ij - E_ij) / sqrt(E_ij * (1 - row_i/N) * (1 - col_j/N)).
Also the automated-vs-manual movement association (hand_pred x hand_true).

Input : results/integration/behavioral_data.csv (scripts/build_behavioral_data.py)
Output (in results/hand_associations/):
    chi2_results.csv   one row per test: chi2, dof, p, Cramer's V, N
    residuals.csv      long format: test, hand class, other class, observed, expected, adj. residual
    figS1_residuals.{png,pdf}
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from smb import paths

HAND_VARS = {'hand_pred': ['S', 'M', 'L', 'XL'],
             'hand_true': ['RS', 'IR', 'PH', 'RP']}
OTHER_VARS = {'face_true': ['NE', 'SM', 'FR', 'OF'],
              'gaze_true': ['FG', 'GS'],
              'voice_true': ['SL', 'SP', 'NS']}
HAND_LABEL = {'hand_pred': 'Automated movement magnitude', 'hand_true': 'Manual movement type'}
OTHER_LABEL = {'face_true': 'Facial expression', 'gaze_true': 'Gaze', 'voice_true': 'Vocal behavior'}


def contingency(data, row_var, col_var, row_order, col_order):
    d = data[[row_var, col_var]].dropna()
    table = pd.crosstab(d[row_var], d[col_var])
    return table.reindex(index=[r for r in row_order if r in table.index],
                         columns=[c for c in col_order if c in table.columns])


def test(table):
    observed = table.values.astype(float)
    chi2, p, dof, expected = chi2_contingency(observed, correction=False)
    n = observed.sum()
    v = np.sqrt(chi2 / (n * (min(observed.shape) - 1)))
    row_p = observed.sum(axis=1, keepdims=True) / n
    col_p = observed.sum(axis=0, keepdims=True) / n
    resid = (observed - expected) / np.sqrt(expected * (1 - row_p) * (1 - col_p))
    return chi2, dof, p, v, int(n), expected, resid


def plot_residuals(ax, table, resid, title):
    vlim = np.abs(resid).max()
    im = ax.imshow(resid, cmap='RdBu_r', vmin=-vlim, vmax=vlim, aspect='auto')
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(resid.shape[0]):
        for j in range(resid.shape[1]):
            r = resid[i, j]
            ax.text(j, i, f'{r:.1f}' + ('*' if abs(r) > 1.96 else ''), ha='center', va='center',
                    fontsize=9, color='white' if abs(r) > 0.6 * vlim else 'black')
    ax.set_title(title, fontsize=10)
    return im


def main():
    out = paths.results_dir('hand_associations')
    data = pd.read_csv(paths.results_dir('integration') / 'behavioral_data.csv')
    rows, resid_rows = [], []
    fig, axes = plt.subplots(3, 2, figsize=(11, 11))

    tests = [(h, o) for o in OTHER_VARS for h in HAND_VARS] + [('hand_pred', 'hand_true')]
    for hand_var, other_var in tests:
        col_order = OTHER_VARS.get(other_var) or HAND_VARS[other_var]
        table = contingency(data, hand_var, other_var, HAND_VARS[hand_var], col_order)
        chi2, dof, p, v, n, expected, resid = test(table)
        rows.append(dict(hand=hand_var, other=other_var, chi2=round(chi2, 2), dof=dof, p=p,
                         cramers_v=round(v, 4), n=n))
        for i, hc in enumerate(table.index):
            for j, oc in enumerate(table.columns):
                resid_rows.append(dict(hand=hand_var, other=other_var, hand_class=hc, other_class=oc,
                                       observed=int(table.iat[i, j]), expected=round(expected[i, j], 1),
                                       adj_residual=round(resid[i, j], 2)))
        if other_var in OTHER_VARS:
            r_idx = list(OTHER_VARS).index(other_var)
            c_idx = list(HAND_VARS).index(hand_var)
            # rows = other modality, columns = hand class (easier to read side by side)
            im = plot_residuals(axes[r_idx, c_idx], table.T, resid.T,
                                f'{OTHER_LABEL[other_var]} x {HAND_LABEL[hand_var]}\n'
                                f'χ²({dof}) = {chi2:.2f}, V = {v:.2f}')
            fig.colorbar(im, ax=axes[r_idx, c_idx], fraction=0.046)

    fig.text(0.5, 0.005, 'Adjusted standardized residuals. Red = more often than expected under '
             'independence, blue = less often; * |r| > 1.96.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'figS1_residuals.{ext}', dpi=300, bbox_inches='tight')

    results = pd.DataFrame(rows)
    results.to_csv(out / 'chi2_results.csv', index=False)
    pd.DataFrame(resid_rows).to_csv(out / 'residuals.csv', index=False)
    with pd.option_context('display.width', 140):
        print(results.to_string(index=False))
    print(f'\nWrote {out}/chi2_results.csv, residuals.csv, figS1_residuals.png/pdf')


if __name__ == '__main__':
    main()
