"""
Step 1: Exploratory Data Analysis (EDA)
AG News Classification Dataset
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter
import re
import string
import os

# ── Load Data ──────────────────────────────────────────────────────────────────
print("Loading data...")
script_dir = os.path.dirname(os.path.abspath(__file__))
train_df = pd.read_csv(os.path.join(script_dir, 'train.csv'))
test_df  = pd.read_csv(os.path.join(script_dir, 'test.csv'))

train_df.columns = ['class_index', 'title', 'description']
test_df.columns  = ['class_index', 'title', 'description']

CLASS_NAMES = {1: 'World', 2: 'Sports', 3: 'Business', 4: 'Sci/Tech'}
CLASS_COLORS = {1: '#4C72B0', 2: '#55A868', 3: '#C44E52', 4: '#8172B2'}

train_df['class_name'] = train_df['class_index'].map(CLASS_NAMES)
test_df['class_name']  = test_df['class_index'].map(CLASS_NAMES)

# Combine title + description
train_df['text'] = train_df['title'].fillna('') + ' ' + train_df['description'].fillna('')
test_df['text']  = test_df['title'].fillna('')  + ' ' + test_df['description'].fillna('')

print(f"Train: {len(train_df):,} samples | Test: {len(test_df):,} samples")

# ── 1.1  Pie Chart ─────────────────────────────────────────────────────────────
print("\n[1/4] Drawing Pie Chart...")

counts = train_df['class_name'].value_counts()
colors = [CLASS_COLORS[k] for k in [1,2,3,4]]
labels = [CLASS_NAMES[k] for k in [1,2,3,4]]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor('#0F0F1A')

for ax in axes:
    ax.set_facecolor('#0F0F1A')

# Train pie
wedges, texts, autotexts = axes[0].pie(
    [counts[l] for l in labels],
    labels=labels, colors=colors,
    autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(edgecolor='#0F0F1A', linewidth=2),
    textprops=dict(color='white', fontsize=12)
)
for at in autotexts:
    at.set_color('white')
    at.set_fontsize(11)
    at.set_fontweight('bold')
axes[0].set_title('Train Set — Class Distribution\n(120,000 samples)',
                  color='white', fontsize=14, fontweight='bold', pad=15)

# Test pie
test_counts = test_df['class_name'].value_counts()
wedges2, texts2, autotexts2 = axes[1].pie(
    [test_counts[l] for l in labels],
    labels=labels, colors=colors,
    autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(edgecolor='#0F0F1A', linewidth=2),
    textprops=dict(color='white', fontsize=12)
)
for at in autotexts2:
    at.set_color('white')
    at.set_fontsize(11)
    at.set_fontweight('bold')
axes[1].set_title('Test Set — Class Distribution\n(7,600 samples)',
                  color='white', fontsize=14, fontweight='bold', pad=15)

fig.suptitle('AG News: Class Balance Analysis', color='white', fontsize=16,
             fontweight='bold', y=1.02)
plt.tight_layout()
os.makedirs('outputs', exist_ok=True)
plt.savefig(os.path.join('outputs', 'eda_1_pie_chart.png'),
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("  ✓ Saved eda_1_pie_chart.png")

# ── 1.2  Text Length Statistics ────────────────────────────────────────────────
print("\n[2/4] Computing Text Statistics...")

train_df['word_count']  = train_df['text'].apply(lambda x: len(x.split()))
train_df['char_count']  = train_df['text'].apply(len)
train_df['max_word_len'] = train_df['text'].apply(
    lambda x: max((len(w) for w in x.split()), default=0))
train_df['min_word_len'] = train_df['text'].apply(
    lambda x: min((len(w) for w in x.split()), default=0))

print("\n  === Overall Text Statistics (Train) ===")
print(f"  Average word count   : {train_df['word_count'].mean():.1f}")
print(f"  Max word count       : {train_df['word_count'].max()}")
print(f"  Min word count       : {train_df['word_count'].min()}")
print(f"  Avg max word length  : {train_df['max_word_len'].mean():.1f}")
print(f"  Avg min word length  : {train_df['min_word_len'].mean():.1f}")

# Find actual longest and shortest words
all_words = ' '.join(train_df['text'].sample(5000, random_state=42)).split()
all_words_clean = [w for w in all_words if w.isalpha()]
longest_word  = max(all_words_clean, key=len)
shortest_word = min(all_words_clean, key=len)
print(f"\n  Longest word (sample) : '{longest_word}' ({len(longest_word)} chars)")
print(f"  Shortest word (sample): '{shortest_word}' ({len(shortest_word)} chars)")

# Word count distribution by class
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#0F0F1A')

# Word count distribution
ax = axes[0]
ax.set_facecolor('#1A1A2E')
for cls_idx, cls_name in CLASS_NAMES.items():
    subset = train_df[train_df['class_index'] == cls_idx]['word_count']
    ax.hist(subset, bins=40, alpha=0.7, color=CLASS_COLORS[cls_idx],
            label=cls_name, edgecolor='none')
ax.set_xlabel('Word Count', color='white', fontsize=12)
ax.set_ylabel('Frequency', color='white', fontsize=12)
ax.set_title('Word Count Distribution by Class', color='white',
             fontsize=14, fontweight='bold')
ax.tick_params(colors='white')
ax.spines['bottom'].set_color('#555')
ax.spines['left'].set_color('#555')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(facecolor='#1A1A2E', edgecolor='#555', labelcolor='white', fontsize=10)
ax.axvline(train_df['word_count'].mean(), color='yellow', linestyle='--',
           linewidth=1.5, label=f"Mean={train_df['word_count'].mean():.0f}")

# Box plot
ax2 = axes[1]
ax2.set_facecolor('#1A1A2E')
data_by_class = [train_df[train_df['class_index']==i]['word_count'].values
                 for i in [1,2,3,4]]
bp = ax2.boxplot(data_by_class, patch_artist=True,
                 medianprops=dict(color='white', linewidth=2))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
for element in ['whiskers', 'caps', 'fliers']:
    for item in bp[element]:
        item.set_color('#888')
ax2.set_xticklabels(labels, color='white', fontsize=11)
ax2.set_ylabel('Word Count', color='white', fontsize=12)
ax2.set_title('Word Count Box Plot by Class', color='white',
              fontsize=14, fontweight='bold')
ax2.tick_params(colors='white')
ax2.spines['bottom'].set_color('#555')
ax2.spines['left'].set_color('#555')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

fig.suptitle('AG News: Text Length Analysis', color='white',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join('outputs', 'eda_2_text_length.png'),
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("  ✓ Saved eda_2_text_length.png")

# ── 1.3  Word Cloud (manual implementation via bar chart) ──────────────────────
print("\n[3/4] Generating Word Frequency Charts (Word Cloud style)...")

# English stopwords (built-in list)
STOPWORDS = {
    'the','a','an','and','or','but','in','on','at','to','for','of','with',
    'by','from','as','is','was','are','were','be','been','being','have',
    'has','had','do','does','did','will','would','could','should','may',
    'might','shall','can','need','dare','ought','used','it','its','this',
    'that','these','those','i','me','my','we','our','you','your','he','his',
    'she','her','they','their','them','us','who','which','what','when',
    'where','how','all','each','every','both','few','more','most','other',
    'some','such','no','nor','not','only','same','so','than','too','very',
    'just','about','after','also','back','because','come','could','day',
    'first','get','go','good','into','know','last','like','long','look',
    'make','new','now','old','one','over','people','said','say','see',
    'she','still','their','time','two','up','use','way','well','work',
    'year','s','re','ve','ll','d','t','m','reuters','ap','said','says',
    'new','year','years','two','three','four','five','one','week','month'
}

def get_top_words(texts, n=30):
    words = []
    for text in texts:
        text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        words.extend([w for w in text.split() if w not in STOPWORDS and len(w) > 3])
    return Counter(words).most_common(n)

fig, axes = plt.subplots(2, 2, figsize=(18, 14))
fig.patch.set_facecolor('#0F0F1A')

for idx, (cls_idx, cls_name) in enumerate(CLASS_NAMES.items()):
    ax = axes[idx // 2][idx % 2]
    ax.set_facecolor('#0D0D1A')

    subset_texts = train_df[train_df['class_index'] == cls_idx]['text'].tolist()
    top_words = get_top_words(subset_texts, n=25)
    words, freqs = zip(*top_words)

    # Normalize for color intensity
    max_f = max(freqs)
    norm_freqs = [f / max_f for f in freqs]

    color = CLASS_COLORS[cls_idx]
    bar_colors = [matplotlib.colors.to_rgba(color, alpha=0.4 + 0.6 * nf)
                  for nf in norm_freqs]

    bars = ax.barh(range(len(words)), freqs, color=bar_colors, edgecolor='none')

    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words, color='white', fontsize=11)
    ax.tick_params(axis='x', colors='#888')
    ax.invert_yaxis()
    ax.set_xlabel('Frequency', color='#888', fontsize=10)
    ax.set_title(f'📰 {cls_name} — Top Keywords',
                 color=color, fontsize=14, fontweight='bold', pad=10)
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add freq labels
    for bar, freq in zip(bars, freqs):
        ax.text(bar.get_width() + max_f * 0.01, bar.get_y() + bar.get_height()/2,
                f'{freq:,}', va='center', color='#aaa', fontsize=8)

fig.suptitle('AG News: Top Keywords per Category\n(Word Cloud Alternative)',
             color='white', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join('outputs', 'eda_3_wordcloud.png'),
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("  ✓ Saved eda_3_wordcloud.png")

# ── 1.4  Summary Stats Table ───────────────────────────────────────────────────
print("\n[4/4] Summary Statistics Table...")

stats = []
for cls_idx, cls_name in CLASS_NAMES.items():
    subset = train_df[train_df['class_index'] == cls_idx]
    stats.append({
        'Category': cls_name,
        'Count': len(subset),
        'Avg Words': f"{subset['word_count'].mean():.1f}",
        'Max Words': subset['word_count'].max(),
        'Min Words': subset['word_count'].min(),
        'Avg Max Word Len': f"{subset['max_word_len'].mean():.1f}",
    })

stats_df = pd.DataFrame(stats)
print(stats_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 3))
fig.patch.set_facecolor('#0F0F1A')
ax.set_facecolor('#0F0F1A')
ax.axis('off')

col_labels = stats_df.columns.tolist()
cell_text  = stats_df.values.tolist()

table = ax.table(
    cellText=cell_text,
    colLabels=col_labels,
    cellLoc='center',
    loc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2.2)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor('#333')
    if row == 0:
        cell.set_facecolor('#2A2A4A')
        cell.set_text_props(color='white', fontweight='bold')
    else:
        cat = cell_text[row-1][0]
        cls_idx = [k for k, v in CLASS_NAMES.items() if v == cat][0]
        cell.set_facecolor('#1A1A2E' if row % 2 == 0 else '#151525')
        cell.set_text_props(color=CLASS_COLORS[cls_idx] if col == 0 else 'white')

ax.set_title('AG News — EDA Summary Statistics (Train Set)',
             color='white', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join('outputs', 'eda_4_stats_table.png'),
            dpi=150, bbox_inches='tight', facecolor='#0F0F1A')
plt.close()
print("  ✓ Saved eda_4_stats_table.png")

print("\n✅ Step 1 EDA Complete! All charts saved.")
