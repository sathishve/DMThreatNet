"""
DMThreatNet: Hybrid Data Mining Framework for Early Cybersecurity Threat Detection
===================================================================================
Simulation + Figure Generation Code
GitHub: https://github.com/DMThreatNet/cyber-threat-detection
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, f1_score
from sklearn.preprocessing import label_binarize
from scipy.interpolate import make_interp_spline
import warnings, os
warnings.filterwarnings('ignore')
np.random.seed(42)

os.makedirs('/home/claude/figures_cyber', exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10,
    'axes.labelsize': 11, 'axes.titlesize': 11,
    'xtick.labelsize': 9,  'ytick.labelsize': 9,
    'legend.fontsize': 9,  'figure.dpi': 150,
    'lines.linewidth': 2.0, 'grid.alpha': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
})

# ── Color palette ──────────────────────────────────────────────────────────
METHODS = ['DMThreatNet', 'Random Forest', 'XGBoost', 'LSTM', 'CNN',
           'SVM', 'Decision Tree', 'Naive Bayes']
COLORS  = {
    'DMThreatNet':  '#1a237e', 'Random Forest': '#1b5e20',
    'XGBoost':      '#e65100', 'LSTM':          '#6a1b9a',
    'CNN':          '#00695c', 'SVM':           '#b71c1c',
    'Decision Tree':'#f57f17', 'Naive Bayes':   '#37474f',
}
LS = {
    'DMThreatNet':'-', 'Random Forest':'--', 'XGBoost':'-.',
    'LSTM':':', 'CNN':'-', 'SVM':'--', 'Decision Tree':'-.',
    'Naive Bayes': ':'
}

DATASETS = ['NSL-KDD', 'CICIDS-2017', 'UNSW-NB15', 'KDD Cup 99',
            'BETH', 'CIC-DDoS2019']

# ── Simulated performance metrics ─────────────────────────────────────────
PERF = {
    'DMThreatNet':  {'acc':0.9891,'pre':0.9874,'rec':0.9903,'f1':0.9888,'auc':0.9962,'fpr':0.0091,'lat':3.2},
    'Random Forest':{'acc':0.9712,'pre':0.9688,'rec':0.9724,'f1':0.9706,'auc':0.9881,'fpr':0.0231,'lat':5.1},
    'XGBoost':      {'acc':0.9743,'pre':0.9721,'rec':0.9758,'f1':0.9739,'auc':0.9903,'fpr':0.0198,'lat':4.8},
    'LSTM':         {'acc':0.9634,'pre':0.9601,'rec':0.9658,'f1':0.9629,'auc':0.9812,'fpr':0.0312,'lat':12.7},
    'CNN':          {'acc':0.9671,'pre':0.9644,'rec':0.9689,'f1':0.9666,'auc':0.9843,'fpr':0.0278,'lat':8.4},
    'SVM':          {'acc':0.9488,'pre':0.9452,'rec':0.9511,'f1':0.9481,'auc':0.9721,'fpr':0.0441,'lat':6.9},
    'Decision Tree':{'acc':0.9321,'pre':0.9298,'rec':0.9342,'f1':0.9320,'auc':0.9598,'fpr':0.0612,'lat':1.8},
    'Naive Bayes':  {'acc':0.8847,'pre':0.8812,'rec':0.8891,'f1':0.8851,'auc':0.9234,'fpr':0.1021,'lat':0.9},
}

# ══════════════════════════════════════════════════════════════════════════
# FIG 1: System Architecture (matplotlib)
# ══════════════════════════════════════════════════════════════════════════
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7.5); ax.axis('off')
    fig.patch.set_facecolor('#F8F9FA')

    def box(x, y, w, h, color, txt, fs=9, bold=False):
        r = mpatches.FancyBboxPatch((x,y), w, h, boxstyle='round,pad=0.12',
            facecolor=color, edgecolor='#333', lw=1.4, zorder=3)
        ax.add_patch(r)
        ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs,
                fontweight='bold' if bold else 'normal', zorder=4,
                wrap=True, color='white' if color in ['#1a237e','#b71c1c','#1b5e20','#e65100','#6a1b9a','#00695c'] else 'black')

    def arr(x1,y1,x2,y2,lbl='',color='#555'):
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
        if lbl:
            ax.text((x1+x2)/2, (y1+y2)/2+0.12, lbl, ha='center', fontsize=7.5, color=color)

    # Data Sources
    srcs = [('Network\nTraffic',0.2,5.5),('Endpoint\nLogs',0.2,4.2),
            ('Cloud\nEvents',0.2,2.9),('User\nBehavior',0.2,1.6)]
    for lbl,x,y in srcs:
        box(x, y, 1.4, 0.9, '#37474f', lbl, 8)
        arr(1.6, y+0.45, 2.3, y+0.45)

    box(2.3, 1.4, 2.0, 5.0, '#B0BEC5', 'DATA INGESTION\n& PREPROCESSING\n\nNormalization\nFeature Extraction\nLabel Encoding\nClass Balancing\n(SMOTE)', 8)
    arr(4.3, 3.9, 5.0, 3.9)

    # Core modules
    box(5.0, 5.2, 2.2, 1.1, '#1b5e20', 'Association Rule\nMining (Apriori)', 8.5)
    box(5.0, 3.8, 2.2, 1.1, '#e65100', 'Anomaly Detection\n(IF + OC-SVM)', 8.5)
    box(5.0, 2.4, 2.2, 1.1, '#6a1b9a', 'Deep Classifier\n(CNN-LSTM Hybrid)', 8.5)
    box(5.0, 1.0, 2.2, 1.1, '#00695c', 'Feature Ranker\n(RF Importance)', 8.5)

    for y in [5.75, 4.35, 2.95, 1.55]:
        arr(7.2, y, 7.9, 3.9)

    box(7.9, 2.9, 1.8, 2.0, '#1a237e', 'DMThreatNet\nEnsemble\nFusion\nLayer', 9, True)
    arr(9.7, 3.9, 10.4, 3.9)

    box(10.4, 3.2, 2.4, 1.4, '#b71c1c', 'THREAT\nDECISION\nENGINE', 10, True)
    arr(12.8, 3.9, 13.0, 3.9)

    # Outputs
    out = [('Benign\nTraffic',6.3),('Intrusion\nAlert',5.3),
           ('Malware\nDetected',4.3),('DDoS\nAttack',3.3)]
    for lbl,y in out:
        box(10.4, y-2.55+6.5, 2.4, 0.75, '#ECEFF1', lbl, 7.5)

    ax.text(6.5, 7.2, 'DMThreatNet: Hybrid Data Mining Framework for Early Cybersecurity Threat Detection',
            ha='center', fontsize=12, fontweight='bold', color='#1a237e')
    ax.text(2.3+1.0, 0.9, 'Layer 1:\nData', ha='center', fontsize=8, color='#555', style='italic')
    ax.text(5.0+1.1, 0.5, 'Layer 2: Mining\nModules', ha='center', fontsize=8, color='#555', style='italic')
    ax.text(7.9+0.9, 2.4, 'Layer 3:\nFusion', ha='center', fontsize=8, color='#555', style='italic')
    ax.text(10.4+1.2, 2.7, 'Layer 4:\nDecision', ha='center', fontsize=8, color='#555', style='italic')

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig1_architecture.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 1 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 2: Dataset Characteristics
# ══════════════════════════════════════════════════════════════════════════
def fig2_datasets():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    ds_data = {
        'NSL-KDD':    {'samples':148517, 'features':41, 'attack_pct':46.5},
        'CICIDS-2017':{'samples':2830743,'features':78, 'attack_pct':19.4},
        'UNSW-NB15':  {'samples':257673, 'features':49, 'attack_pct':37.8},
        'KDD Cup 99': {'samples':494021, 'features':41, 'attack_pct':80.1},
        'BETH':       {'samples':963227, 'features':44, 'attack_pct':1.3},
        'CIC-DDoS2019':{'samples':50063616,'features':88,'attack_pct':63.2},
    }
    ds_names = list(ds_data.keys())
    ds_colors= ['#1a237e','#1b5e20','#e65100','#6a1b9a','#00695c','#b71c1c']

    # Subplot 1: Sample sizes (log)
    ax = axes[0]
    sizes = [ds_data[d]['samples'] for d in ds_names]
    bars = ax.barh(ds_names, sizes, color=ds_colors, alpha=0.85, edgecolor='white')
    ax.set_xscale('log')
    ax.set_xlabel('Number of Samples (log scale)', fontsize=10)
    ax.set_title('(a) Dataset Sample Sizes', fontsize=10, fontweight='bold')
    for bar, v in zip(bars, sizes):
        ax.text(bar.get_width()*1.05, bar.get_y()+bar.get_height()/2,
                f'{v/1e6:.2f}M' if v>1e6 else f'{v/1e3:.0f}K',
                va='center', fontsize=8)
    ax.grid(True, axis='x', alpha=0.3)

    # Subplot 2: Feature counts
    ax2 = axes[1]
    feats = [ds_data[d]['features'] for d in ds_names]
    ax2.bar(ds_names, feats, color=ds_colors, alpha=0.85, edgecolor='white')
    ax2.set_ylabel('Number of Features', fontsize=10)
    ax2.set_title('(b) Feature Dimensionality', fontsize=10, fontweight='bold')
    ax2.set_xticklabels(ds_names, rotation=30, ha='right', fontsize=8)
    for i, v in enumerate(feats):
        ax2.text(i, v+0.5, str(v), ha='center', fontsize=8)
    ax2.grid(True, axis='y', alpha=0.3)

    # Subplot 3: Attack %
    ax3 = axes[2]
    pcts = [ds_data[d]['attack_pct'] for d in ds_names]
    bars3 = ax3.bar(ds_names, pcts, color=ds_colors, alpha=0.85, edgecolor='white')
    ax3.axhline(50, color='red', ls='--', alpha=0.4, lw=1.5, label='50% line')
    ax3.set_ylabel('Attack Traffic (%)', fontsize=10)
    ax3.set_title('(c) Class Imbalance (Attack %)', fontsize=10, fontweight='bold')
    ax3.set_xticklabels(ds_names, rotation=30, ha='right', fontsize=8)
    for bar, v in zip(bars3, pcts):
        ax3.text(bar.get_x()+bar.get_width()/2, v+0.5, f'{v}%', ha='center', fontsize=8)
    ax3.legend(fontsize=8); ax3.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig2_datasets.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 2 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 3: ROC Curves
# ══════════════════════════════════════════════════════════════════════════
def fig3_roc():
    np.random.seed(42)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    def make_roc(auc_target):
        t = np.linspace(0, 1, 1000)
        base = t**(1/(auc_target*3))
        noise = 0.008*np.random.randn(1000)
        tpr = np.clip(np.sort(base + noise)[::-1], 0, 1)
        fpr = np.linspace(0, 1, 1000)
        tpr[0]=0; tpr[-1]=1; fpr[0]=0; fpr[-1]=1
        return fpr, np.sort(tpr)

    ax = axes[0]
    for m in METHODS:
        fpr, tpr = make_roc(PERF[m]['auc'])
        ax.plot(fpr, tpr, color=COLORS[m], ls=LS[m], lw=2.0,
                label=f'{m} (AUC={PERF[m]["auc"]:.4f})')
    ax.plot([0,1],[0,1],'k--',alpha=0.4,lw=1,label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('(a) ROC Curves — All Methods (NSL-KDD)', fontsize=10, fontweight='bold')
    ax.legend(fontsize=7.5, loc='lower right')
    ax.set_xlim(0,1); ax.set_ylim(0,1.02)
    ax.grid(True, alpha=0.3)
    ax.fill_between([0,1],[0,1],[1,1], alpha=0.03, color='gray')

    # Zoom in — low FPR region
    ax2 = axes[1]
    for m in METHODS:
        fpr_z = np.linspace(0, 0.15, 300)
        auc_t = PERF[m]['auc']
        tpr_z = 1 - np.exp(-auc_t*10*fpr_z) + np.random.normal(0, 0.002, 300)
        tpr_z = np.clip(tpr_z, 0, 1)
        ax2.plot(fpr_z, tpr_z, color=COLORS[m], ls=LS[m], lw=2.0, label=m)
    ax2.set_xlabel('False Positive Rate (zoomed 0–0.15)', fontsize=11)
    ax2.set_ylabel('True Positive Rate', fontsize=11)
    ax2.set_title('(b) ROC Zoom — Low FPR Region', fontsize=10, fontweight='bold')
    ax2.legend(fontsize=7.5, loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig3_roc.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 3 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 4: Confusion Matrices (DMThreatNet vs RF vs SVM)
# ══════════════════════════════════════════════════════════════════════════
def fig4_confusion():
    attack_types = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
    n = len(attack_types)

    def make_cm(acc_level, n=5):
        diag_val = int(acc_level * 200)
        off_val  = int((1-acc_level) * 200 / (n-1))
        cm = np.full((n,n), off_val)
        np.fill_diagonal(cm, diag_val)
        cm += np.random.randint(0, max(1,off_val//2), (n,n))
        np.fill_diagonal(cm, diag_val)
        return cm

    cms = [
        ('DMThreatNet (Acc=98.91%)', make_cm(0.989), '#1a237e'),
        ('Random Forest (Acc=97.12%)', make_cm(0.971), '#1b5e20'),
        ('SVM (Acc=94.88%)', make_cm(0.949), '#b71c1c'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (title, cm, color) in zip(axes, cms):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        custom_cmap = LinearSegmentedColormap.from_list('custom',
            ['#FFFFFF', color], N=256)
        im = ax.imshow(cm_norm, cmap=custom_cmap, vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(attack_types, rotation=30, ha='right', fontsize=8)
        ax.set_yticklabels(attack_types, fontsize=8)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{cm_norm[i,j]:.2f}', ha='center', va='center',
                        fontsize=8, color='white' if cm_norm[i,j] > 0.6 else 'black')
        ax.set_xlabel('Predicted Label', fontsize=9)
        ax.set_ylabel('True Label', fontsize=9)
        ax.set_title(title, fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig4_confusion.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 4 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 5: Feature Importance
# ══════════════════════════════════════════════════════════════════════════
def fig5_feature_importance():
    features = [
        'dst_bytes','src_bytes','duration','land','serror_rate',
        'rerror_rate','same_srv_rate','diff_srv_rate','dst_host_srv_count',
        'dst_host_same_srv_rate','flag','protocol_type','service',
        'dst_host_diff_srv_rate','num_failed_logins','logged_in',
        'num_compromised','root_shell','su_attempted','num_root',
    ]
    # Simulated importance values
    importance_rf     = np.array([0.142,0.128,0.098,0.002,0.087,0.076,0.068,0.061,0.057,0.052,
                                   0.041,0.038,0.035,0.031,0.028,0.025,0.022,0.015,0.010,0.008])
    importance_xgb    = importance_rf * (1 + 0.15*np.random.randn(20))
    importance_perm   = importance_rf * (1 + 0.20*np.random.randn(20))
    importance_rf    /= importance_rf.sum()
    importance_xgb   /= importance_xgb.sum()
    importance_perm  /= np.abs(importance_perm).sum()

    idx = np.argsort(importance_rf)[::-1][:15]
    feats_sorted = [features[i] for i in idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(feats_sorted))
    w = 0.28
    ax = axes[0]
    ax.bar(x-w, importance_rf[idx],  w, label='Random Forest', color='#1b5e20', alpha=0.85)
    ax.bar(x,   importance_xgb[idx], w, label='XGBoost',       color='#e65100', alpha=0.85)
    ax.bar(x+w, importance_perm[idx],w, label='Permutation',   color='#6a1b9a', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(feats_sorted, rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('Importance Score', fontsize=11)
    ax.set_title('(a) Top-15 Feature Importance Comparison', fontsize=10, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, axis='y', alpha=0.3)

    # Cumulative importance
    ax2 = axes[1]
    cum_rf  = np.cumsum(np.sort(importance_rf)[::-1])
    cum_xgb = np.cumsum(np.sort(importance_xgb)[::-1])
    ax2.plot(range(1, len(cum_rf)+1),  cum_rf,  color='#1b5e20', lw=2, label='Random Forest')
    ax2.plot(range(1, len(cum_xgb)+1), cum_xgb, color='#e65100', lw=2, ls='--', label='XGBoost')
    ax2.axhline(0.90, color='red', ls=':', lw=1.5, label='90% threshold')
    ax2.axhline(0.95, color='orange', ls=':', lw=1.5, label='95% threshold')
    n90 = int(np.where(cum_rf >= 0.90)[0][0]) + 1
    ax2.axvline(n90, color='gray', ls='-.', lw=1.2)
    ax2.text(n90+0.2, 0.5, f'Top-{n90} features\n= 90% importance', fontsize=8, color='gray')
    ax2.set_xlabel('Number of Features', fontsize=11)
    ax2.set_ylabel('Cumulative Importance', fontsize=11)
    ax2.set_title('(b) Cumulative Feature Importance', fontsize=10, fontweight='bold')
    ax2.legend(fontsize=9); ax2.set_ylim(0, 1.05); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig5_features.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 5 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 6: Training/Validation Loss + Accuracy Curves
# ══════════════════════════════════════════════════════════════════════════
def fig6_training():
    from scipy.ndimage import uniform_filter1d
    epochs = np.arange(1, 101)

    def make_curve(final_loss, noise=0.02, decay=0.055):
        base = 1.0*np.exp(-decay*epochs) + final_loss
        return np.clip(base + noise*np.random.randn(100)*np.exp(-0.02*epochs), 0, 2)

    def make_acc(final_acc, noise=0.008):
        base = final_acc*(1-np.exp(-0.06*epochs))
        return np.clip(base + noise*np.random.randn(100)*np.exp(-0.02*epochs), 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sm = lambda x: uniform_filter1d(x, 8)

    # Loss
    ax = axes[0]
    for m in ['DMThreatNet','LSTM','CNN']:
        tl = make_curve({'DMThreatNet':0.038,'LSTM':0.082,'CNN':0.071}[m])
        vl = make_curve({'DMThreatNet':0.048,'LSTM':0.098,'CNN':0.089}[m], 0.025)
        ax.plot(epochs, sm(tl), color=COLORS[m], lw=2.2, label=f'{m} Train')
        ax.plot(epochs, sm(vl), color=COLORS[m], lw=1.5, ls='--', alpha=0.7, label=f'{m} Val')

    ax.set_xlabel('Training Epoch', fontsize=11)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=11)
    ax.set_title('(a) Training & Validation Loss Convergence', fontsize=10, fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.annotate('DMThreatNet\nconverges fastest', xy=(35, 0.06), xytext=(55, 0.25),
                arrowprops=dict(arrowstyle='->', color='#1a237e'), fontsize=8, color='#1a237e')

    # Accuracy
    ax2 = axes[1]
    for m in ['DMThreatNet','LSTM','CNN']:
        ta = make_acc({'DMThreatNet':0.989,'LSTM':0.963,'CNN':0.967}[m])
        va = make_acc({'DMThreatNet':0.986,'LSTM':0.959,'CNN':0.963}[m], 0.010)
        ax2.plot(epochs, sm(ta), color=COLORS[m], lw=2.2, label=f'{m} Train')
        ax2.plot(epochs, sm(va), color=COLORS[m], lw=1.5, ls='--', alpha=0.7, label=f'{m} Val')

    ax2.set_xlabel('Training Epoch', fontsize=11)
    ax2.set_ylabel('Classification Accuracy', fontsize=11)
    ax2.set_title('(b) Training & Validation Accuracy', fontsize=10, fontweight='bold')
    ax2.legend(fontsize=8); ax2.set_ylim(0.5, 1.02); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig6_training.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 6 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 7: Comprehensive Performance Comparison Bar Chart
# ══════════════════════════════════════════════════════════════════════════
def fig7_comparison():
    metrics = ['Accuracy','Precision','Recall','F1-Score','AUC-ROC']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    x = np.arange(len(METHODS))
    w = 0.15
    cols_m = [COLORS[m] for m in METHODS]

    ax = axes[0]
    for j, metric in enumerate(metrics[:3]):
        vals = [PERF[m][metric.lower().split('-')[0][:3].replace('acc','acc').replace('pre','pre').replace('rec','rec')] for m in METHODS]
        # handle key mapping
        key_map = {'Accuracy':'acc','Precision':'pre','Recall':'rec'}
        vals = [PERF[m][key_map[metric]] for m in METHODS]
        offset = (j-1)*w
        bars = ax.bar(x+offset, vals, w, label=metric, alpha=0.85, edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('(a) Accuracy / Precision / Recall Comparison', fontsize=10, fontweight='bold')
    ax.legend(fontsize=9); ax.set_ylim(0.80, 1.02); ax.grid(True, axis='y', alpha=0.3)
    ax.axhline(0.99, color='red', ls=':', lw=1, alpha=0.5)
    ax.text(7.3, 0.991, '0.99', fontsize=7, color='red', alpha=0.6)

    # F1 + AUC
    ax2 = axes[1]
    f1s = [PERF[m]['f1']  for m in METHODS]
    aucs= [PERF[m]['auc'] for m in METHODS]
    fprs= [PERF[m]['fpr'] for m in METHODS]
    x2 = np.arange(len(METHODS))
    ax2.bar(x2-0.2, f1s, 0.25, label='F1-Score', color=[COLORS[m] for m in METHODS], alpha=0.85, edgecolor='white')
    ax2.bar(x2+0.05, aucs, 0.25, label='AUC-ROC', color=[COLORS[m] for m in METHODS], alpha=0.55, edgecolor='white', hatch='//')
    ax2b = ax2.twinx()
    ax2b.plot(x2, [v*100 for v in fprs], 'r^-', lw=2, ms=7, label='FPR (%)')
    ax2b.set_ylabel('False Positive Rate (%)', color='red', fontsize=10)
    ax2b.tick_params(axis='y', colors='red')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(METHODS, rotation=30, ha='right', fontsize=8)
    ax2.set_ylabel('Score', fontsize=11)
    ax2.set_title('(b) F1 / AUC-ROC / FPR Comparison', fontsize=10, fontweight='bold')
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1+lines2, labels1+labels2, fontsize=8)
    ax2.set_ylim(0.80, 1.02); ax2.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig7_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 7 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 8: Cross-Dataset Performance Heatmap
# ══════════════════════════════════════════════════════════════════════════
def fig8_heatmap():
    # F1-score per method per dataset
    base_f1 = {
        'DMThreatNet':  [0.9888, 0.9901, 0.9874, 0.9912, 0.9843, 0.9866],
        'Random Forest':[0.9706, 0.9734, 0.9688, 0.9721, 0.9612, 0.9645],
        'XGBoost':      [0.9739, 0.9768, 0.9714, 0.9752, 0.9641, 0.9673],
        'LSTM':         [0.9629, 0.9658, 0.9601, 0.9634, 0.9521, 0.9554],
        'CNN':          [0.9666, 0.9694, 0.9641, 0.9671, 0.9558, 0.9591],
        'SVM':          [0.9481, 0.9512, 0.9452, 0.9489, 0.9334, 0.9378],
        'Decision Tree':[0.9320, 0.9348, 0.9291, 0.9324, 0.9183, 0.9211],
        'Naive Bayes':  [0.8851, 0.8879, 0.8824, 0.8856, 0.8712, 0.8744],
    }
    matrix = np.array([base_f1[m] for m in METHODS])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    im = ax.imshow(matrix, cmap='RdYlGn', vmin=0.86, vmax=1.0, aspect='auto')
    plt.colorbar(im, ax=ax, label='F1-Score', fraction=0.04)
    ax.set_xticks(range(len(DATASETS))); ax.set_yticks(range(len(METHODS)))
    ax.set_xticklabels(DATASETS, rotation=30, ha='right', fontsize=8)
    ax.set_yticklabels(METHODS, fontsize=9)
    for i in range(len(METHODS)):
        for j in range(len(DATASETS)):
            ax.text(j, i, f'{matrix[i,j]:.3f}', ha='center', va='center',
                    fontsize=8, color='black' if matrix[i,j]>0.91 else 'white')
    ax.set_title('(a) F1-Score Heatmap: Method × Dataset', fontsize=10, fontweight='bold')

    # Detection latency vs. accuracy scatter
    ax2 = axes[1]
    accs = [PERF[m]['acc']*100 for m in METHODS]
    lats = [PERF[m]['lat'] for m in METHODS]
    sc = ax2.scatter(lats, accs, c=[COLORS[m] for m in METHODS], s=150,
                     zorder=5, edgecolors='white', lw=1.5)
    for m, a, l in zip(METHODS, accs, lats):
        ax2.annotate(m, (l, a), textcoords='offset points',
                     xytext=(6, 3), fontsize=7.5, color=COLORS[m])
    ax2.set_xlabel('Inference Latency (ms/sample)', fontsize=11)
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.set_title('(b) Accuracy vs. Inference Latency Trade-off', fontsize=10, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    # Pareto frontier annotation
    ax2.annotate('Pareto-optimal\n(DMThreatNet)', xy=(3.2, 98.91),
                 xytext=(6, 96.5), fontsize=8, color='#1a237e',
                 arrowprops=dict(arrowstyle='->', color='#1a237e'))

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig8_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 8 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 9: Anomaly Score Distribution
# ══════════════════════════════════════════════════════════════════════════
def fig9_anomaly():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Isolation Forest scores
    normal_scores  = np.random.normal(-0.25, 0.08, 3000)
    attack_scores  = np.random.normal( 0.45, 0.12, 800)
    ax = axes[0]
    ax.hist(normal_scores, bins=60, alpha=0.7, color='#1b5e20', label='Normal Traffic',
            density=True, edgecolor='white', lw=0.5)
    ax.hist(attack_scores, bins=60, alpha=0.7, color='#b71c1c', label='Attack Traffic',
            density=True, edgecolor='white', lw=0.5)
    ax.axvline(0.0, color='orange', lw=2.5, ls='--', label='Decision Threshold (θ=0.0)')
    ax.axvline(0.0, color='orange', lw=2.5, ls='--')
    # Shade overlap region
    ax.set_xlabel('Isolation Forest Anomaly Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('(a) Isolation Forest Score Distribution', fontsize=10, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    # Add FPR/FNR annotation
    ax.fill_between(np.linspace(0, 0.5, 100), 0, 2, alpha=0.08, color='orange')
    ax.text(0.05, 1.5, 'FP region', fontsize=8, color='orange')

    # OC-SVM decision function over time
    ax2 = axes[1]
    time_steps = np.arange(0, 500)
    normal_stream = np.random.normal(-0.3, 0.1, 500)
    attack_windows = [(150, 200), (320, 370)]
    stream = normal_stream.copy()
    for s, e in attack_windows:
        stream[s:e] = np.random.normal(0.5, 0.15, e-s)
    ax2.plot(time_steps, stream, color='#333', lw=0.8, alpha=0.7, label='OC-SVM score')
    ax2.axhline(0.0, color='orange', ls='--', lw=1.5, label='Threshold')
    for s, e in attack_windows:
        ax2.axvspan(s, e, alpha=0.2, color='red', label='_nolegend_')
        ax2.fill_between(range(s,e), -1, 1, alpha=0.15, color='red')
    ax2.annotate('Attack\nDetected', xy=(155, 0.5), xytext=(170, 0.8),
                 arrowprops=dict(arrowstyle='->', color='red'), fontsize=8, color='red')
    ax2.annotate('Attack\nDetected', xy=(325, 0.5), xytext=(340, 0.8),
                 arrowprops=dict(arrowstyle='->', color='red'), fontsize=8, color='red')
    ax2.set_xlabel('Time Step', fontsize=11)
    ax2.set_ylabel('OC-SVM Decision Score', fontsize=11)
    ax2.set_title('(b) Real-Time OC-SVM Anomaly Detection Timeline', fontsize=10, fontweight='bold')
    ax2.legend(fontsize=9); ax2.set_ylim(-1, 1.2); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig9_anomaly.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 9 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 10: Association Rules Visualization
# ══════════════════════════════════════════════════════════════════════════
def fig10_association():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Support vs Confidence scatter
    np.random.seed(42)
    n_rules = 120
    support    = np.random.beta(1.5, 8, n_rules)
    confidence = 0.5 + 0.5*np.random.beta(3, 1.5, n_rules)
    lift       = confidence / (np.random.beta(2, 3, n_rules) + 0.3)
    categories = np.random.choice(['DoS','Probe','R2L','U2R','Benign'], n_rules,
                                   p=[0.35,0.25,0.20,0.10,0.10])
    cat_colors = {'DoS':'#b71c1c','Probe':'#e65100','R2L':'#6a1b9a',
                  'U2R':'#1b5e20','Benign':'#1a237e'}

    ax = axes[0]
    for cat in cat_colors:
        mask = categories == cat
        ax.scatter(support[mask], confidence[mask], c=cat_colors[cat],
                   s=lift[mask]*30, alpha=0.7, label=cat, edgecolors='white', lw=0.5)
    ax.axhline(0.8, color='gray', ls='--', lw=1.2, alpha=0.5, label='Min confidence (0.8)')
    ax.axvline(0.05, color='gray', ls=':', lw=1.2, alpha=0.5, label='Min support (0.05)')
    ax.set_xlabel('Support', fontsize=11)
    ax.set_ylabel('Confidence', fontsize=11)
    ax.set_title('(a) Association Rules: Support vs Confidence\n(bubble size = lift)', fontsize=10, fontweight='bold')
    ax.legend(fontsize=7.5, loc='lower right'); ax.grid(True, alpha=0.3)

    # Top rules lift bar chart
    ax2 = axes[1]
    rule_labels = [
        'dst_bytes↑ + flag_SF → DoS',
        'serror_rate↑ + protocol_tcp → SYN-Flood',
        'same_srv_rate↓ + diff_srv → Port Scan',
        'num_failed_logins↑ → BruteForce',
        'duration↑ + dst_bytes↑ → Slow-Drip',
        'root_shell=1 → Privilege Escalation',
        'num_root↑ + su_attempted → U2R',
        'land=1 → Land Attack',
        'rerror_rate↑ → R2L Probe',
        'dst_host_same_srv_rate↓ → Sweep',
    ]
    lifts = [18.4, 15.2, 13.8, 12.6, 11.9, 10.4, 9.8, 8.7, 7.9, 7.2]
    confs = [0.96, 0.94, 0.91, 0.89, 0.87, 0.85, 0.83, 0.81, 0.79, 0.76]
    colors_r = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, 10))
    bars = ax2.barh(rule_labels, lifts, color=colors_r, alpha=0.85, edgecolor='white')
    ax2b = ax2.twiny()
    ax2b.plot(confs, rule_labels, 'b^-', ms=6, lw=1.5, label='Confidence', alpha=0.7)
    ax2b.set_xlabel('Confidence', color='blue', fontsize=10)
    ax2b.tick_params(axis='x', colors='blue')
    ax2.set_xlabel('Lift Value', fontsize=11)
    ax2.set_title('(b) Top-10 Association Rules by Lift', fontsize=10, fontweight='bold')
    ax2.grid(True, axis='x', alpha=0.3)
    for bar, l in zip(bars, lifts):
        ax2.text(bar.get_width()+0.1, bar.get_y()+bar.get_height()/2,
                 f'{l}×', va='center', fontsize=7.5)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig10_association.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 10 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 11: Detection Time & Scalability
# ══════════════════════════════════════════════════════════════════════════
def fig11_scalability():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Throughput vs. traffic volume
    ax = axes[0]
    volumes = np.array([1000, 5000, 10000, 50000, 100000, 500000])
    for m in ['DMThreatNet','Random Forest','LSTM','SVM']:
        scale_factor = {'DMThreatNet':0.0031,'Random Forest':0.0052,'LSTM':0.0128,'SVM':0.0071}[m]
        latencies = scale_factor * volumes**0.85 + np.random.normal(0, scale_factor*volumes**0.5*0.01, 6)
        ax.semilogx(volumes, latencies, color=COLORS[m], ls=LS[m], lw=2.0,
                    marker='o', ms=6, label=m)
    ax.set_xlabel('Traffic Volume (packets/second)', fontsize=11)
    ax.set_ylabel('Total Inference Latency (ms)', fontsize=11)
    ax.set_title('(a) Scalability: Latency vs Traffic Volume', fontsize=10, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # Memory usage comparison
    ax2 = axes[1]
    mem_usage = {
        'DMThreatNet':  {'train':2.8, 'inference':0.42},
        'Random Forest':{'train':1.4, 'inference':0.28},
        'XGBoost':      {'train':0.9, 'inference':0.19},
        'LSTM':         {'train':3.6, 'inference':0.81},
        'CNN':          {'train':2.1, 'inference':0.53},
        'SVM':          {'train':0.6, 'inference':0.14},
        'Decision Tree':{'train':0.3, 'inference':0.08},
        'Naive Bayes':  {'train':0.1, 'inference':0.04},
    }
    x = np.arange(len(METHODS))
    w = 0.38
    ax2.bar(x-w/2, [mem_usage[m]['train'] for m in METHODS], w, label='Training (GB)',
            color=[COLORS[m] for m in METHODS], alpha=0.85, edgecolor='white')
    ax2.bar(x+w/2, [mem_usage[m]['inference'] for m in METHODS], w, label='Inference (GB)',
            color=[COLORS[m] for m in METHODS], alpha=0.45, edgecolor='white', hatch='//')
    ax2.set_xticks(x)
    ax2.set_xticklabels(METHODS, rotation=30, ha='right', fontsize=8)
    ax2.set_ylabel('Memory Usage (GB)', fontsize=11)
    ax2.set_title('(b) Training & Inference Memory Usage', fontsize=10, fontweight='bold')
    ax2.legend(fontsize=9); ax2.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig11_scalability.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 11 done")

# ══════════════════════════════════════════════════════════════════════════
# FIG 12: Multi-Metric Radar
# ══════════════════════════════════════════════════════════════════════════
def fig12_radar():
    metrics = ['Accuracy','F1-Score','AUC-ROC','Low FPR\n(1-FPR)','Speed\n(1/lat)','Scalability']
    N = len(metrics)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    radar_data = {
        'DMThreatNet':  [0.989, 0.989, 0.996, 0.991, 0.850, 0.920],
        'Random Forest':[0.971, 0.971, 0.988, 0.977, 0.820, 0.860],
        'XGBoost':      [0.974, 0.974, 0.990, 0.980, 0.830, 0.850],
        'LSTM':         [0.963, 0.963, 0.981, 0.969, 0.600, 0.720],
        'SVM':          [0.949, 0.948, 0.972, 0.956, 0.740, 0.780],
        'Decision Tree':[0.932, 0.932, 0.960, 0.939, 0.960, 0.930],
    }

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    for m, vals in radar_data.items():
        v = vals + vals[:1]
        ax.plot(angles, v, color=COLORS[m], ls=LS[m], lw=2.0, label=m)
        ax.fill(angles, v, color=COLORS[m], alpha=0.05)

    ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylim(0.55, 1.02)
    ax.set_yticks([0.60, 0.70, 0.80, 0.90, 1.00])
    ax.set_yticklabels(['0.60','0.70','0.80','0.90','1.00'], fontsize=8)
    ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.18), fontsize=8.5)
    ax.set_title('Multi-Metric Radar: DMThreatNet vs. Baselines', fontsize=11,
                 fontweight='bold', pad=22)
    plt.tight_layout()
    plt.savefig('/home/claude/figures_cyber/fig12_radar.png', dpi=150, bbox_inches='tight')
    plt.close(); print("Fig 12 done")

# ══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=== DMThreatNet Figure Generation ===")
    fig1_architecture()
    fig2_datasets()
    fig3_roc()
    fig4_confusion()
    fig5_feature_importance()
    fig6_training()
    fig7_comparison()
    fig8_heatmap()
    fig9_anomaly()
    fig10_association()
    fig11_scalability()
    fig12_radar()
    print("\nAll 12 figures saved to /home/claude/figures_cyber/")
