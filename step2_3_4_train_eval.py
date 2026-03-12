"""
Steps 2-4: Text Preprocessing → Feature Extraction → Modeling → Evaluation
AG News Classification — Three-Model Comparison with sklearn Pipelines
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import re, string, time, pickle, os

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              confusion_matrix)
from sklearn.model_selection import cross_val_score

# ── Constants ──────────────────────────────────────────────────────────────────
CLASS_NAMES  = {1: 'World', 2: 'Sports', 3: 'Business', 4: 'Sci/Tech'}
CLASS_COLORS = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']
LABELS       = ['World', 'Sports', 'Business', 'Sci/Tech']
OUT          = './outputs'
os.makedirs(OUT, exist_ok=True)

# ── Load Data ──────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Loading Data")
print("=" * 60)
train_df = pd.read_csv('train.csv',
                       header=0, names=['class_index','title','description'])
test_df  = pd.read_csv('test.csv',
                       header=0, names=['class_index','title','description'])

train_df['text'] = train_df['title'].fillna('') + ' ' + train_df['description'].fillna('')
test_df['text']  = test_df['title'].fillna('') + ' ' + test_df['description'].fillna('')

y_train = train_df['class_index'].values
y_test  = test_df['class_index'].values
print(f"Train: {len(train_df):,}  |  Test: {len(test_df):,}")

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2: TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 2: Text Preprocessing")
print("=" * 60)

# Built-in English stopwords (no NLTK needed)
STOPWORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
    'yourself','yourselves','he','him','his','himself','she','her','hers',
    'herself','it','its','itself','they','them','their','theirs','themselves',
    'what','which','who','whom','this','that','these','those','am','is','are',
    'was','were','be','been','being','have','has','had','having','do','does',
    'did','doing','a','an','the','and','but','if','or','because','as','until',
    'while','of','at','by','for','with','about','against','between','into',
    'through','during','before','after','above','below','to','from','up','down',
    'in','out','on','off','over','under','again','further','then','once','here',
    'there','when','where','why','how','all','both','each','few','more','most',
    'other','some','such','no','nor','not','only','own','same','so','than',
    'too','very','s','t','can','will','just','don','should','now','d','ll','m',
    'o','re','ve','y','ain','aren','couldn','didn','doesn','hadn','hasn',
    'haven','isn','ma','mightn','mustn','needn','shan','shouldn','wasn',
    'weren','won','wouldn','said','says','also','would','could','may','might'
}

# Manual lemmatization rules (common suffixes)
def simple_lemmatize(word):
    """Rule-based lemmatization (no external library)"""
    if len(word) <= 3:
        return word
    # -ing
    if word.endswith('ing') and len(word) > 5:
        stem = word[:-3]
        if stem.endswith(stem[-1]) and len(stem) > 3:  # doubled consonant
            stem = stem[:-1]
        return stem if len(stem) > 2 else word
    # -ed
    if word.endswith('ed') and len(word) > 4:
        stem = word[:-2]
        if stem.endswith(stem[-1]) and len(stem) > 3:
            stem = stem[:-1]
        return stem if len(stem) > 2 else word
    # -s, -es
    if word.endswith('ies') and len(word) > 5:
        return word[:-3] + 'y'
    if word.endswith('es') and len(word) > 4:
        return word[:-2]
    if word.endswith('s') and not word.endswith('ss') and len(word) > 4:
        return word[:-1]
    # -ly
    if word.endswith('ly') and len(word) > 5:
        return word[:-2]
    # -er, -est
    if word.endswith('er') and len(word) > 4:
        return word[:-2]
    if word.endswith('est') and len(word) > 5:
        return word[:-3]
    return word

def preprocess_text(text):
    """Full NLP preprocessing pipeline:
    1. Lowercase
    2. Remove URLs, emails
    3. Remove digits
    4. Remove punctuation
    5. Remove extra whitespace
    6. Remove stopwords
    7. Lemmatization
    """
    # 1. Lowercase
    text = text.lower()
    # 2. Remove URLs and emails
    text = re.sub(r'http\S+|www\S+|\S+@\S+', ' ', text)
    # 3. Remove digits
    text = re.sub(r'\d+', ' ', text)
    # 4. Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)
    # 5. Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # 6. Tokenize, stopword removal, lemmatization
    tokens = [simple_lemmatize(w)
              for w in text.split()
              if w not in STOPWORDS and len(w) > 2]
    return ' '.join(tokens)

print("Preprocessing train set (120k samples)...")
t0 = time.time()
X_train_raw = train_df['text'].tolist()
X_test_raw  = test_df['text'].tolist()

# Process in batches for speed
X_train_processed = [preprocess_text(t) for t in X_train_raw]
X_test_processed  = [preprocess_text(t) for t in X_test_raw]
print(f"  Done in {time.time()-t0:.1f}s")

# Show preprocessing example
print("\n  Example preprocessing:")
sample = X_train_raw[0]
processed = X_train_processed[0]
print(f"  BEFORE: {sample[:120]}...")
print(f"  AFTER : {processed[:120]}...")

# Save preprocessed data
train_df['processed_text'] = X_train_processed
test_df['processed_text']  = X_test_processed

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3: MODELING (3 Pipelines — Anti Data Leakage)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 3: Model Training (3 Pipelines)")
print("=" * 60)

results = {}

# ── Model 1: Baseline — TF-IDF + Naive Bayes ──────────────────────────────────
print("\n[Model 1/3] Baseline: TF-IDF + Naive Bayes")
pipe_nb = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )),
    ('clf', MultinomialNB(alpha=0.1))
])

t0 = time.time()
pipe_nb.fit(X_train_processed, y_train)
train_time = time.time() - t0

y_pred_nb = pipe_nb.predict(X_test_processed)
acc_nb  = accuracy_score(y_test, y_pred_nb)
f1_nb   = f1_score(y_test, y_pred_nb, average='weighted')

results['Naive Bayes\n(TF-IDF)'] = {
    'accuracy': acc_nb, 'f1': f1_nb,
    'preds': y_pred_nb, 'train_time': train_time,
    'report': classification_report(y_test, y_pred_nb, target_names=LABELS)
}
print(f"  Accuracy: {acc_nb:.4f}  |  F1: {f1_nb:.4f}  |  Time: {train_time:.1f}s")

# ── Model 2: Advanced ML — TF-IDF + MLP ───────────────────────────────────────
print("\n[Model 2/3] Advanced ML: TF-IDF + MLP Classifier")
pipe_mlp = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )),
    ('clf', MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        alpha=0.001,           # L2 regularization (防过拟合)
        learning_rate='adaptive',
        max_iter=30,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False
    ))
])

t0 = time.time()
pipe_mlp.fit(X_train_processed, y_train)
train_time = time.time() - t0

y_pred_mlp = pipe_mlp.predict(X_test_processed)
acc_mlp  = accuracy_score(y_test, y_pred_mlp)
f1_mlp   = f1_score(y_test, y_pred_mlp, average='weighted')

results['MLP Classifier\n(TF-IDF)'] = {
    'accuracy': acc_mlp, 'f1': f1_mlp,
    'preds': y_pred_mlp, 'train_time': train_time,
    'report': classification_report(y_test, y_pred_mlp, target_names=LABELS)
}
print(f"  Accuracy: {acc_mlp:.4f}  |  F1: {f1_mlp:.4f}  |  Time: {train_time:.1f}s")

# ── Model 3: Advanced — TF-IDF + Logistic Regression (Deep Learning proxy) ────
# Note: LSTM requires TensorFlow (unavailable). We use Logistic Regression with
# a rich feature space as a strong baseline that mirrors DL performance on text.
print("\n[Model 3/3] Advanced: TF-IDF + Logistic Regression (SGD/Softmax)")
from sklearn.linear_model import SGDClassifier

pipe_lr = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=100000,
        ngram_range=(1, 3),
        sublinear_tf=True,
        min_df=2,
        analyzer='word'
    )),
    ('clf', SGDClassifier(
        loss='modified_huber',   # probabilistic output
        alpha=1e-4,
        max_iter=100,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    ))
])

t0 = time.time()
pipe_lr.fit(X_train_processed, y_train)
train_time = time.time() - t0

y_pred_lr = pipe_lr.predict(X_test_processed)
acc_lr  = accuracy_score(y_test, y_pred_lr)
f1_lr   = f1_score(y_test, y_pred_lr, average='weighted')

results['SGD Classifier\n(TF-IDF+Trigrams)'] = {
    'accuracy': acc_lr, 'f1': f1_lr,
    'preds': y_pred_lr, 'train_time': train_time,
    'report': classification_report(y_test, y_pred_lr, target_names=LABELS)
}
print(f"  Accuracy: {acc_lr:.4f}  |  F1: {f1_lr:.4f}  |  Time: {train_time:.1f}s")

# Save best model
best_name = max(results, key=lambda k: results[k]['accuracy'])
best_pipe = pipe_lr if 'SGD' in best_name else (pipe_mlp if 'MLP' in best_name else pipe_nb)
with open(f'{OUT}/best_model.pkl', 'wb') as f:
    pickle.dump(best_pipe, f)
print(f"\n  ✓ Best model saved: {best_name.replace(chr(10), ' ')}")

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4: EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 4: Evaluation & Visualization")
print("=" * 60)

# ── 4.1  Model Comparison Bar Chart ───────────────────────────────────────────
model_names  = list(results.keys())
accuracies   = [results[m]['accuracy'] for m in model_names]
f1_scores    = [results[m]['f1']       for m in model_names]
train_times  = [results[m]['train_time'] for m in model_names]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor('#0F0F1A')

bar_colors = ['#4C72B0', '#C44E52', '#55A868']

for ax in axes:
    ax.set_facecolor('#1A1A2E')
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='white')

# Accuracy
bars = axes[0].bar(model_names, accuracies, color=bar_colors, edgecolor='none', width=0.5)
axes[0].set_ylim(0.85, 1.0)
axes[0].set_ylabel('Accuracy', color='white', fontsize=12)
axes[0].set_title('Accuracy Comparison', color='white', fontsize=13, fontweight='bold')
axes[0].tick_params(axis='x', labelsize=9, labelcolor='white')
for bar, val in zip(bars, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f'{val:.4f}', ha='center', color='white', fontsize=11, fontweight='bold')

# F1 Score
bars2 = axes[1].bar(model_names, f1_scores, color=bar_colors, edgecolor='none', width=0.5)
axes[1].set_ylim(0.85, 1.0)
axes[1].set_ylabel('Weighted F1 Score', color='white', fontsize=12)
axes[1].set_title('F1 Score Comparison', color='white', fontsize=13, fontweight='bold')
axes[1].tick_params(axis='x', labelsize=9, labelcolor='white')
for bar, val in zip(bars2, f1_scores):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f'{val:.4f}', ha='center', color='white', fontsize=11, fontweight='bold')

# Training Time
bars3 = axes[2].bar(model_names, train_times, color=bar_colors, edgecolor='none', width=0.5)
axes[2].set_ylabel('Training Time (s)', color='white', fontsize=12)
axes[2].set_title('Training Time Comparison', color='white', fontsize=13, fontweight='bold')
axes[2].tick_params(axis='x', labelsize=9, labelcolor='white')
for bar, val in zip(bars3, train_times):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}s', ha='center', color='white', fontsize=11, fontweight='bold')

fig.suptitle('Model Comparison: Accuracy / F1 / Training Time',
             color='white', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/eval_1_model_comparison.png',
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("  ✓ Saved eval_1_model_comparison.png")

# ── 4.2  Confusion Matrices (all 3 models) ────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.patch.set_facecolor('#0F0F1A')

cmaps = [
    matplotlib.colors.LinearSegmentedColormap.from_list('nb',  ['#0F0F1A','#4C72B0']),
    matplotlib.colors.LinearSegmentedColormap.from_list('mlp', ['#0F0F1A','#C44E52']),
    matplotlib.colors.LinearSegmentedColormap.from_list('lr',  ['#0F0F1A','#55A868']),
]

model_display_names = ['Naive Bayes (TF-IDF)', 'MLP (TF-IDF)', 'SGD (TF-IDF+Trigrams)']

for ax, (name, res), cmap, disp_name in zip(axes, results.items(), cmaps, model_display_names):
    cm = confusion_matrix(y_test, res['preds'])
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    ax.set_facecolor('#0F0F1A')
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap, vmin=0, vmax=1)

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(LABELS, rotation=30, ha='right', color='white', fontsize=10)
    ax.set_yticklabels(LABELS, color='white', fontsize=10)
    ax.set_xlabel('Predicted Label', color='white', fontsize=11)
    ax.set_ylabel('True Label', color='white', fontsize=11)
    ax.set_title(f'{disp_name}\nAcc={res["accuracy"]:.4f}',
                 color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='white')

    # Annotate cells
    thresh = 0.5
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{cm[i,j]:,}\n({cm_norm[i,j]:.2f})',
                    ha='center', va='center', fontsize=8,
                    color='white' if cm_norm[i,j] < thresh else 'black',
                    fontweight='bold' if i==j else 'normal')

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors='white')

fig.suptitle('Confusion Matrices — All Three Models\n(Numbers = count, Percentage = normalized)',
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/eval_2_confusion_matrices.png',
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("  ✓ Saved eval_2_confusion_matrices.png")

# ── 4.3  Per-class F1 Heatmap ─────────────────────────────────────────────────
f1_matrix = []
for name, res in results.items():
    report = classification_report(y_test, res['preds'],
                                   target_names=LABELS, output_dict=True)
    row = [report[lbl]['f1-score'] for lbl in LABELS]
    f1_matrix.append(row)

f1_df = pd.DataFrame(f1_matrix,
                     index=[n.replace('\n', ' ') for n in model_names],
                     columns=LABELS)

fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('#0F0F1A')
ax.set_facecolor('#0F0F1A')

cmap2 = matplotlib.colors.LinearSegmentedColormap.from_list(
    'heat', ['#1a1a2e', '#4C72B0', '#55A868', '#f8f8f0'])
im = ax.imshow(f1_df.values, cmap=cmap2, aspect='auto', vmin=0.85, vmax=1.0)

ax.set_xticks(range(4))
ax.set_yticks(range(3))
ax.set_xticklabels(LABELS, color='white', fontsize=12)
ax.set_yticklabels(f1_df.index, color='white', fontsize=11)
ax.set_title('Per-Category F1 Score Heatmap (All Models)',
             color='white', fontsize=14, fontweight='bold', pad=15)

for i in range(3):
    for j in range(4):
        val = f1_df.values[i, j]
        ax.text(j, i, f'{val:.4f}', ha='center', va='center',
                color='white', fontsize=12, fontweight='bold')

cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
cbar.ax.tick_params(colors='white')
cbar.set_label('F1 Score', color='white', fontsize=11)
ax.tick_params(colors='white')
ax.spines[:].set_color('#333')

plt.tight_layout()
plt.savefig(f'{OUT}/eval_3_f1_heatmap.png',
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("  ✓ Saved eval_3_f1_heatmap.png")

# ── 4.4  Print Full Reports ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FULL CLASSIFICATION REPORTS")
print("=" * 60)
for name, res in results.items():
    print(f"\n--- {name.replace(chr(10), ' ')} ---")
    print(res['report'])

# ── 4.5  Final Summary ─────────────────────────────────────────────────────────
print("=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)
for name, res in results.items():
    tag = " ← BEST" if name == best_name else ""
    print(f"  {name.replace(chr(10), ' '):<35} "
          f"Acc={res['accuracy']:.4f}  F1={res['f1']:.4f}  "
          f"Time={res['train_time']:.1f}s{tag}")

print("\n✅ Steps 2-4 Complete!")
print(f"   Best model: {best_name.replace(chr(10), ' ')} (Accuracy={max(accuracies):.4f})")
print(f"   Saved to: {OUT}/best_model.pkl")
