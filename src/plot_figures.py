import matplotlib
matplotlib.use("Agg")
def draw_all(FD, FIGDIR, show_=True):
    import matplotlib.pyplot as plt, pandas as pd, numpy as np
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'legend.fontsize': 9, 'xtick.labelsize': 10, 'ytick.labelsize': 10})
    OI = {'mBERT': '#0072B2', 'DistilBERT': '#56B4E9', 'BanglaBERT': '#009E73', 'RoBERTa': '#CC79A7', 'Bi-LSTM': '#D55E00', 'LSTM': '#E69F00', 'TFIDF-LR': '#000000'}
    LS = {'mBERT': '-', 'DistilBERT': '--', 'BanglaBERT': '-.', 'RoBERTa': (0, (3, 1, 1, 1, 1, 1)), 'Bi-LSTM': ':', 'LSTM': (0, (5, 1)), 'TFIDF-LR': (0, (1, 1))}
    MK = {'mBERT': 'o', 'DistilBERT': 's', 'BanglaBERT': '^', 'RoBERTa': 'P', 'Bi-LSTM': 'D', 'LSTM': 'v', 'TFIDF-LR': 'x'}
    HT = {'mBERT': '', 'DistilBERT': '//', 'BanglaBERT': '..', 'RoBERTa': '++', 'Bi-LSTM': 'xx', 'LSTM': '\\\\', 'TFIDF-LR': '--'}
    LAB = lambda m: 'TF-IDF + LR' if m == 'TFIDF-LR' else m
    PAPER = ['mBERT', 'DistilBERT', 'BanglaBERT', 'RoBERTa', 'Bi-LSTM', 'LSTM', 'TFIDF-LR']
    def save(fig, name):
        for e in ('png', 'pdf'): fig.savefig(f'{FIGDIR}/{name}.{e}', dpi=300, bbox_inches='tight')
        plt.show() if show_ else plt.close(fig)
    H = pd.read_csv(f'{FD}/fig04_histories.csv'); fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in [m for m in PAPER if m in set(H.model)]:
        g = H[H.model == m].reset_index(drop=True); b = g.val_loss.idxmin()
        for k, col in enumerate(['val_acc', 'val_loss']):
            ax[k].plot(g.epoch, g[col], ls=LS[m], marker=MK[m], ms=4, color=OI[m], label=m)
            ax[k].plot(g.epoch[b], g[col][b], '*', ms=12, color=OI[m], markeredgecolor='k')
    ax[0].set(xlabel='Epoch', ylabel='Validation accuracy'); ax[1].set(xlabel='Epoch', ylabel='Validation loss')
    ax[0].legend(frameon=False, ncol=2); [a.grid(alpha=.3) for a in ax]; plt.tight_layout(); save(fig, 'Fig_04_training_curves')
    R = pd.read_csv(f'{FD}/fig05_roc.csv'); AU = pd.read_csv(f'{FD}/fig05_auc.csv').set_index('model').auc; fig, ax = plt.subplots(figsize=(5.4, 5.0)); axin = ax.inset_axes([.36, .47, .60, .40])
    for m in [m for m in PAPER if m in set(R.model)]:
        g = R[R.model == m]
        ax.plot(g.fpr, g.tpr, ls=LS[m], color=OI[m], lw=1.6, label=f'{LAB(m)} ({AU[m]:.4f})'); axin.plot(g.fpr, g.tpr, ls=LS[m], color=OI[m], lw=1.4)
    ax.plot([0, 1], [0, 1], color='grey', ls=':', lw=1); ax.set(xlabel='False positive rate', ylabel='True positive rate', xlim=(0, 1), ylim=(0, 1.01))
    axin.set(xlim=(0, .1), ylim=(.9, 1)); axin.grid(alpha=.3); ax.legend(title='Model (AUC)', loc='lower right', frameon=True, fontsize=8, title_fontsize=8.5)
    plt.tight_layout(); save(fig, 'Fig_05_roc_all_models')
    cm = pd.read_csv(f'{FD}/fig06_confusion.csv', index_col=0).values; fig, ax = plt.subplots(figsize=(4.0, 3.6)); ax.imshow(cm, cmap='Blues')
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f'{v:,}\n({100 * v / cm[i].sum():.2f}%)', ha='center', va='center', fontsize=12, color='white' if v > cm.max() / 2 else 'black')
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'], xlabel='Predicted class', ylabel='True class')
    plt.tight_layout(); save(fig, 'Fig_06_confusion_mBERT')
    Q = pd.read_csv(f'{FD}/fig07_reliability.csv'); ms_ = [m for m in PAPER if m in set(Q.model)]
    fig, axes = plt.subplots(2, len(ms_), figsize=(2.9 * len(ms_), 6.4), sharey=True)
    for j, m in enumerate(ms_):
        for i, tag in enumerate(['uncal', 'ts']):
            g = Q[(Q.model == m) & (Q.setting == tag) & (Q.cnt > 0)]; ax = axes[i, j]; a = g.acc.values; mid = g.mid.values
            ax.bar(mid, a, .05, color=OI[m], edgecolor='k', lw=.4, label='Accuracy'); ax.bar(mid, mid - a, .05, bottom=a, color='none', edgecolor='#CC0000', hatch='//', lw=.4, label='Gap')
            for x_, c_ in zip(mid, g.cnt.values):
                if c_: ax.text(x_, 1.03, str(int(c_)), ha='center', fontsize=6.5, rotation=90)
            ax.plot([.5, 1], [.5, 1], 'k--', lw=.8); ax.set(xlim=(.5, 1), ylim=(0, 1.15))
            ttl = LAB(m) if tag == 'uncal' else f'{LAB(m)}, T = {g["T"].iloc[0]:.2f}'; ax.set_title(f'{ttl}\nECE = {g.ece15.iloc[0]:.2f}%')
        axes[1, j].set_xlabel('Confidence')
    axes[0, 0].set_ylabel('Accuracy (uncalibrated)'); axes[1, 0].set_ylabel('Accuracy (temperature-scaled)'); axes[0, 0].legend(fontsize=8, loc='lower right')
    plt.tight_layout(); save(fig, 'Fig_07_reliability_diagrams')
    Z = pd.read_csv(f'{FD}/fig08_zero_shot.csv'); ms_ = [m for m in PAPER if m in set(Z.model)]; dsets = list(dict.fromkeys(Z.split))
    names = ['WELFake\n(in-domain)' if s == 'test' else s[4:].replace('COVID-Constraint', 'COVID-19\nConstraint') for s in dsets]
    fig, ax = plt.subplots(figsize=(10.5, 4.2)); w = .8 / len(ms_)
    for j, m in enumerate(ms_):
        g = Z[Z.model == m].set_index('split').loc[dsets]
        ax.bar(np.arange(len(dsets)) + j * w, g.auc, w, yerr=[g.auc - g.lo, g.hi - g.auc], capsize=2, color=OI[m], edgecolor='k', lw=.4, hatch=HT[m], label=LAB(m))
    ax.axhline(.5, color='grey', ls=':', lw=1.2); ax.text(len(dsets) - 1 + w * (len(ms_) - .5), .515, 'chance (0.5)', color='grey', fontsize=9, ha='right')
    ax.set_xticks(np.arange(len(dsets)) + w * (len(ms_) - 1) / 2); ax.set_xticklabels(names); ax.set(ylabel='ROC-AUC (95% CI)', ylim=(0, 1.05))
    ax.legend(ncol=len(ms_), loc='upper center', bbox_to_anchor=(.5, 1.16), frameon=False, fontsize=8.5); plt.tight_layout(); save(fig, 'Fig_08_zero_shot_auc')
    C = pd.read_csv(f'{FD}/fig11_ece_vs_bins.csv'); fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for m in [m for m in PAPER if m in set(C.Model)]:
        g = C[C.Model == m]; ax.plot(g.bins, g.ECE, lw=1.4, ls=LS[m], color=OI[m], label=LAB(m))
    ax.axvline(15, color='k', ls=':', lw=.8); ax.set(xlabel='Number of equal-width bins on [0.5, 1]', ylabel='ECE (%)', ylim=(0, None))
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1)); ax.grid(alpha=.3); plt.tight_layout(); save(fig, 'Fig_11_ece_vs_bins')


if __name__ == '__main__':
    import sys
    draw_all(sys.argv[1] if len(sys.argv) > 1 else 'results/figdata', sys.argv[2] if len(sys.argv) > 2 else 'results/figures', show_=False)
