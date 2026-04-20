import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tensorflow.keras.layers import Input, Dense, Embedding, Layer, Dropout
from tensorflow.keras.models import Model
from sklearn.metrics import f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1.  TRANSFORMER BLOCK  (training flag fixed)
# ─────────────────────────────────────────────
class TransformerBlock(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att   = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads
        )
        self.ffn   = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim)
        ])
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = Dropout(dropout_rate)
        self.drop2 = Dropout(dropout_rate)

    def call(self, x, training=False):            # training flag passed through
        attn = self.att(x, x, training=training)
        x    = self.norm1(x + self.drop1(attn, training=training))
        ffn  = self.ffn(x)
        return self.norm2(x + self.drop2(ffn, training=training))


# ─────────────────────────────────────────────
# 2.  PAIRWISE LAYER  (symmetric, no trailing 1)
# ─────────────────────────────────────────────
class PairwiseLayer(Layer):
    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = Dense(units, activation="relu")
        self.dense2 = Dense(units // 2, activation="relu")
        self.out    = Dense(1)

    def call(self, x):
        n  = tf.shape(x)[1]
        xi = tf.tile(tf.expand_dims(x, 2), [1, 1, n, 1])
        xj = tf.tile(tf.expand_dims(x, 1), [1, n, 1, 1])
        diff = tf.abs(xi - xj)
        pair = tf.concat([xi, xj, diff], axis=-1)         # (B,N,N,3d)

        out = self.out(self.dense2(self.dense1(pair)))     # (B,N,N,1)
        out = tf.squeeze(out, axis=-1)                     # (B,N,N)

        # enforce symmetry
        out = (out + tf.transpose(out, [0, 2, 1])) / 2.0
        return tf.sigmoid(out)


# ─────────────────────────────────────────────
# 3.  MODEL
# ─────────────────────────────────────────────
def build_model(seq_len, vocab_size=5, embed_dim=64):
    inp = Input(shape=(seq_len,), dtype=tf.int32)
    x   = Embedding(vocab_size, embed_dim, mask_zero=False)(inp)

    # 3 transformer blocks — deeper = better long-range pairing
    x = TransformerBlock(embed_dim, 4, 256, dropout_rate=0.1)(x)
    x = TransformerBlock(embed_dim, 4, 256, dropout_rate=0.1)(x)
    x = TransformerBlock(embed_dim, 4, 256, dropout_rate=0.1)(x)

    out = PairwiseLayer(units=128)(x)
    return Model(inp, out)


# ─────────────────────────────────────────────
# 4.  STRUCTURE UTILS
# ─────────────────────────────────────────────
def structure_to_matrix(s):
    n   = len(s)
    mat = np.zeros((n, n), dtype=np.float32)
    stack = []
    for i, c in enumerate(s):
        if c == "(":
            stack.append(i)
        elif c == ")" and stack:
            j = stack.pop()
            mat[i][j] = mat[j][i] = 1.0
    return mat


def matrix_to_dotbracket(mat, threshold=0.5):
    n    = len(mat)
    res  = ["."] * n
    used = set()
    pairs = sorted(
        [(mat[i][j], i, j) for i in range(n) for j in range(i + 1, n)],
        reverse=True
    )
    for score, i, j in pairs:
        if score < threshold:
            break
        if i not in used and j not in used:
            res[i] = "("
            res[j] = ")"
            used.add(i); used.add(j)
    return "".join(res)


# ─────────────────────────────────────────────
# 5.  LOSS  — the core fix
#
#  Key insight: with ~2% contact density, the model
#  trivially learns "predict all zeros" and gets 98%
#  cell accuracy while learning nothing.
#
#  Solution: compute contact density per-batch and
#  set pos_weight = neg_count / pos_count dynamically.
#  This forces equal gradient contribution from both
#  classes regardless of sparsity.
# ─────────────────────────────────────────────
def rna_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)

    batch = tf.shape(y_pred)[0]
    N     = tf.shape(y_pred)[1]
    y_pred = tf.reshape(y_pred, [batch, N, N])
    y_true = tf.reshape(y_true, [batch, N, N])

    # diagonal mask — a base cannot pair with itself
    diag_mask = 1.0 - tf.eye(N, batch_shape=[batch])

    # dynamic positive weight: balances class imbalance automatically
    num_pos = tf.reduce_sum(y_true * diag_mask) + 1e-7
    num_neg = tf.reduce_sum((1.0 - y_true) * diag_mask) + 1e-7
    pos_weight = tf.stop_gradient(num_neg / num_pos)
    pos_weight = tf.minimum(pos_weight, 150.0)           # cap at 150×

    # per-element weighted BCE
    bce_elem = -(
        y_true       * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)) * pos_weight +
        (1.0-y_true) * tf.math.log(tf.clip_by_value(1.0 - y_pred, 1e-7, 1.0))
    )

    loss = bce_elem * diag_mask
    return tf.reduce_sum(loss) / (tf.reduce_sum(diag_mask) + 1e-7)


# ─────────────────────────────────────────────
# 6.  METRICS
# ─────────────────────────────────────────────
def compute_metrics(y_true_all, y_pred_all, threshold=0.5):
    y_true_flat = y_true_all.flatten()
    y_pred_flat = (y_pred_all.flatten() >= threshold).astype(np.float32)
    f1  = f1_score(y_true_flat, y_pred_flat, zero_division=0)
    pre = precision_score(y_true_flat, y_pred_flat, zero_division=0)
    rec = recall_score(y_true_flat, y_pred_flat, zero_division=0)
    acc = np.mean(y_true_flat == y_pred_flat)
    return {"F1": f1, "Precision": pre, "Recall": rec, "Accuracy": acc}


def compute_structure_accuracy(true_structs, pred_structs):
    exact, pos_correct, total_pos, total_pred = 0, 0, 0, 0
    for t, p in zip(true_structs, pred_structs):
        t_pairs = set((i,j) for i,c in enumerate(t) for j,d in enumerate(t) if c=="(" and d==")" and i<j)
        p_pairs = set((i,j) for i,c in enumerate(p) for j,d in enumerate(p) if c=="(" and d==")" and i<j)
        exact        += int(t == p)
        pos_correct  += len(t_pairs & p_pairs)
        total_pos    += len(t_pairs)
        total_pred   += len(p_pairs)
    n = len(true_structs)
    pair_prec = pos_correct / (total_pred + 1e-7)
    pair_rec  = pos_correct / (total_pos  + 1e-7)
    pair_f1   = 2 * pair_prec * pair_rec / (pair_prec + pair_rec + 1e-7)
    return {
        "Exact match %":   exact / n * 100,
        "Pair F1":         pair_f1,
        "Pair precision":  pair_prec,
        "Pair recall":     pair_rec,
    }


# ─────────────────────────────────────────────
# 7.  LOAD DATA
# ─────────────────────────────────────────────
from data_loader import load_data
from utils import prepare_X

print("\n Loading data...")
seqs, structs = load_data(max_samples=5000)
X = prepare_X(seqs)
y = np.array([structure_to_matrix(s) for s in structs], dtype=np.float32)

# contact density diagnostics
contact_density = y.sum() / (y.shape[0] * y.shape[1] * y.shape[2])
print(f"X: {X.shape}  Y: {y.shape}")
print(f"Contact density: {contact_density*100:.2f}%  "
      f"→ dynamic pos_weight will be ~{(1-contact_density)/contact_density:.0f}×")

# ─────────────────────────────────────────────
# 8.  BUILD + ASSERT
# ─────────────────────────────────────────────
seq_len = X.shape[1]
model   = build_model(seq_len)
model.build(input_shape=(None, seq_len))
assert len(model.output_shape) == 3, f"Bad output shape: {model.output_shape}"
print(f"Output shape OK: {model.output_shape}")
model.summary()

# ─────────────────────────────────────────────
# 9.  COMPILE
# ─────────────────────────────────────────────
# ReduceLROnPlateau requires a plain float LR — it cannot modify a
# LearningRateSchedule object.  We use a flat 3e-4 start and let
# ReduceLROnPlateau halve it when val_loss stalls.
INITIAL_LR = 3e-4

model.compile(
    optimizer=tf.keras.optimizers.Adam(INITIAL_LR, clipnorm=1.0),
    loss=rna_loss
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=7,
        restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=3, min_lr=1e-6, verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "rna_best.keras", monitor="val_loss",
        save_best_only=True, verbose=0
    ),
]

# ─────────────────────────────────────────────
# 10.  TRAIN
# ─────────────────────────────────────────────
print("\n Training...")
history = model.fit(
    X, y,
    epochs=30,
    batch_size=16,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

# ─────────────────────────────────────────────
# 11.  EVALUATION
# ─────────────────────────────────────────────
print("\n Evaluating on validation set...")
val_idx  = int(len(X) * 0.8)
X_val    = X[val_idx:]
y_val    = y[val_idx:]
s_val    = structs[val_idx:]

y_pred_val = model.predict(X_val, batch_size=16, verbose=0)

metrics = compute_metrics(y_val, y_pred_val)
print("\n─── Cell-level metrics ───────────────────")
for k, v in metrics.items():
    print(f"  {k:12s}: {v:.4f}")

# threshold sweep to find best F1
print("\n─── Threshold sweep ──────────────────────")
best_t, best_f1 = 0.5, 0.0
thresholds = np.arange(0.1, 0.9, 0.05)
f1_scores  = []
for t in thresholds:
    m  = compute_metrics(y_val, y_pred_val, threshold=t)
    f1_scores.append(m["F1"])
    if m["F1"] > best_f1:
        best_f1, best_t = m["F1"], t
print(f"  Best threshold: {best_t:.2f}  →  F1={best_f1:.4f}")

# structure-level metrics
pred_structs = [matrix_to_dotbracket(y_pred_val[i], threshold=best_t)
                for i in range(len(X_val))]
struct_metrics = compute_structure_accuracy(s_val, pred_structs)
print("\n─── Structure-level metrics ──────────────")
for k, v in struct_metrics.items():
    print(f"  {k:20s}: {v:.4f}")

# ─────────────────────────────────────────────
# 12.  QUALITATIVE SAMPLE CHECK
# ─────────────────────────────────────────────
print("\n─── Sample predictions ───────────────────")
for idx in range(min(5, len(X_val))):
    pred_s = matrix_to_dotbracket(y_pred_val[idx], threshold=best_t)
    true_s = s_val[idx]
    match  = sum(a==b for a,b in zip(pred_s, true_s)) / len(true_s) * 100
    print(f"\n  Sample {idx+1}  (char accuracy {match:.1f}%)")
    print(f"  PRED: {pred_s}")
    print(f"  TRUE: {true_s}")

# ─────────────────────────────────────────────
# 13.  VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n Generating visualizations...")
fig = plt.figure(figsize=(20, 22))
fig.patch.set_facecolor("#0f0f1a")
gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

DARK_BG  = "#0f0f1a"
CARD_BG  = "#1a1a2e"
ACCENT1  = "#7b61ff"
ACCENT2  = "#00d4aa"
ACCENT3  = "#ff6b6b"
ACCENT4  = "#ffd166"
TEXT_COL = "#e8e8f0"
GRID_COL = "#2a2a3e"

plt.rcParams.update({
    "text.color":       TEXT_COL,
    "axes.labelcolor":  TEXT_COL,
    "xtick.color":      TEXT_COL,
    "ytick.color":      TEXT_COL,
    "axes.facecolor":   CARD_BG,
    "figure.facecolor": DARK_BG,
    "axes.edgecolor":   GRID_COL,
    "axes.grid":        True,
    "grid.color":       GRID_COL,
    "grid.linewidth":   0.5,
    "font.family":      "monospace",
})

train_loss = history.history["loss"]
val_loss   = history.history["val_loss"]
epochs_ran = range(1, len(train_loss) + 1)

# ── Plot 1: Loss curves ──────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.set_facecolor(CARD_BG)
ax1.plot(epochs_ran, train_loss, color=ACCENT1, lw=2,   label="Train loss", marker="o", ms=4)
ax1.plot(epochs_ran, val_loss,   color=ACCENT2, lw=2,   label="Val loss",   marker="s", ms=4)
best_ep = np.argmin(val_loss) + 1
ax1.axvline(best_ep, color=ACCENT4, lw=1.2, ls="--", alpha=0.8)
ax1.annotate(f"Best epoch {best_ep}\nval_loss={min(val_loss):.4f}",
             xy=(best_ep, min(val_loss)), xytext=(best_ep + 0.5, min(val_loss) + 0.005),
             color=ACCENT4, fontsize=9,
             arrowprops=dict(arrowstyle="->", color=ACCENT4))
ax1.set_title("Training & Validation Loss", color=TEXT_COL, pad=10, fontsize=13)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
ax1.legend(facecolor=CARD_BG, edgecolor=GRID_COL)

# ── Plot 2: Loss delta + LR overlay ─────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.set_facecolor(CARD_BG)
delta = np.array(val_loss) - np.array(train_loss)
colors_delta = [ACCENT3 if d > 0 else ACCENT2 for d in delta]
ax2.bar(list(epochs_ran), delta, color=colors_delta, alpha=0.85)
ax2.axhline(0, color=TEXT_COL, lw=0.8, alpha=0.5)
ax2.set_title("Val − Train loss\n(positive = overfitting)", color=TEXT_COL, pad=10, fontsize=11)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Δ Loss")
if "learning_rate" in history.history:
    ax2b = ax2.twinx()
    ax2b.plot(list(epochs_ran), history.history["learning_rate"],
              color=ACCENT4, lw=1.5, ls="--", alpha=0.8)
    ax2b.set_ylabel("LR", color=ACCENT4)
    ax2b.tick_params(axis="y", labelcolor=ACCENT4)
    ax2b.set_yscale("log")

# ── Plot 3: Threshold vs F1 ──────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
ax3.set_facecolor(CARD_BG)
ax3.plot(thresholds, f1_scores, color=ACCENT1, lw=2, marker="o", ms=4)
ax3.axvline(best_t, color=ACCENT4, lw=1.5, ls="--")
ax3.scatter([best_t], [best_f1], color=ACCENT4, s=80, zorder=5)
ax3.annotate(f"  t={best_t:.2f}\n  F1={best_f1:.3f}",
             xy=(best_t, best_f1), color=ACCENT4, fontsize=9)
ax3.set_title("F1 vs Decision Threshold", color=TEXT_COL, pad=10)
ax3.set_xlabel("Threshold"); ax3.set_ylabel("F1 Score")

# ── Plot 4: Metrics bar chart ────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
ax4.set_facecolor(CARD_BG)
metric_names  = list(metrics.keys())
metric_values = [metrics[k] for k in metric_names]
bar_colors    = [ACCENT1, ACCENT2, ACCENT3, ACCENT4]
bars = ax4.barh(metric_names, metric_values, color=bar_colors, alpha=0.85, height=0.5)
for bar, val in zip(bars, metric_values):
    ax4.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f"{val:.4f}", va="center", color=TEXT_COL, fontsize=10)
ax4.set_xlim(0, 1.15)
ax4.set_title(f"Cell-level Metrics\n(threshold={best_t:.2f})", color=TEXT_COL, pad=10)
ax4.set_xlabel("Score")

# ── Plot 5: Structure pair metrics ──────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor(CARD_BG)
sm_keys = ["Pair F1", "Pair precision", "Pair recall"]
sm_vals = [struct_metrics[k] for k in sm_keys]
bars5   = ax5.bar(sm_keys, sm_vals, color=[ACCENT2, ACCENT3, ACCENT4], alpha=0.85, width=0.5)
for bar, val in zip(bars5, sm_vals):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{val:.3f}", ha="center", color=TEXT_COL, fontsize=10)
ax5.set_ylim(0, 1.15)
ax5.set_title("Structure Pair Metrics", color=TEXT_COL, pad=10)
ax5.set_ylabel("Score")

# ── Plot 6–8: Contact matrix comparisons (3 samples) ────────────────────────
sample_idxs = [0, 1, 2]
for col, si in enumerate(sample_idxs):
    ax = fig.add_subplot(gs[2, col])
    ax.set_facecolor(CARD_BG)

    true_mat = y_val[si]
    pred_mat = y_pred_val[si]
    pred_bin = (pred_mat >= best_t).astype(np.float32)

    # overlay: green=TP, red=FP, blue=FN, black=TN
    vis = np.zeros((*true_mat.shape, 3))
    vis[(true_mat == 1) & (pred_bin == 1)] = [0.0, 0.85, 0.55]   # TP green
    vis[(true_mat == 0) & (pred_bin == 1)] = [1.0, 0.35, 0.35]   # FP red
    vis[(true_mat == 1) & (pred_bin == 0)] = [0.35, 0.55, 1.0]   # FN blue
    vis[(true_mat == 0) & (pred_bin == 0)] = [0.07, 0.07, 0.12]  # TN dark

    ax.imshow(vis, interpolation="nearest", aspect="auto")
    ax.set_title(f"Sample {si+1} contact map", color=TEXT_COL, pad=6, fontsize=10)
    ax.set_xlabel("Position j"); ax.set_ylabel("Position i")

    # mini legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=[0.0, 0.85, 0.55], label="TP"),
        Patch(facecolor=[1.0, 0.35, 0.35], label="FP"),
        Patch(facecolor=[0.35, 0.55, 1.0], label="FN"),
    ]
    ax.legend(handles=legend_elements, loc="upper right",
              facecolor=CARD_BG, edgecolor=GRID_COL, fontsize=7)

# ── Plot 9: Prediction probability heatmap (sample 0) ───────────────────────
ax9 = fig.add_subplot(gs[3, 0])
ax9.set_facecolor(CARD_BG)
im = ax9.imshow(y_pred_val[0], cmap="plasma", vmin=0, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax9, label="Predicted prob")
ax9.set_title("Raw prob heatmap (sample 1)", color=TEXT_COL, pad=6, fontsize=10)
ax9.set_xlabel("Position j"); ax9.set_ylabel("Position i")

# ── Plot 10: True contact matrix (sample 0) ─────────────────────────────────
ax10 = fig.add_subplot(gs[3, 1])
ax10.set_facecolor(CARD_BG)
im2  = ax10.imshow(y_val[0], cmap="Blues", vmin=0, vmax=1, aspect="auto")
plt.colorbar(im2, ax=ax10, label="True contact")
ax10.set_title("True contact matrix (sample 1)", color=TEXT_COL, pad=6, fontsize=10)
ax10.set_xlabel("Position j"); ax10.set_ylabel("Position i")

# ── Plot 11: Char accuracy distribution ─────────────────────────────────────
ax11 = fig.add_subplot(gs[3, 2])
ax11.set_facecolor(CARD_BG)
char_accs = []
for i in range(len(X_val)):
    ps = matrix_to_dotbracket(y_pred_val[i], threshold=best_t)
    ts = s_val[i]
    char_accs.append(sum(a==b for a,b in zip(ps, ts)) / len(ts) * 100)
ax11.hist(char_accs, bins=20, color=ACCENT1, alpha=0.85, edgecolor=CARD_BG)
ax11.axvline(np.mean(char_accs), color=ACCENT4, lw=2, ls="--",
             label=f"Mean={np.mean(char_accs):.1f}%")
ax11.set_title("Per-sequence char accuracy\ndistribution", color=TEXT_COL, pad=6, fontsize=10)
ax11.set_xlabel("Char accuracy (%)"); ax11.set_ylabel("Count")
ax11.legend(facecolor=CARD_BG, edgecolor=GRID_COL, fontsize=9)

# Final summary text
summary = (
    f"  MODEL SUMMARY  |  Val F1={metrics['F1']:.4f}  "
    f"Precision={metrics['Precision']:.4f}  "
    f"Recall={metrics['Recall']:.4f}  "
    f"Accuracy={metrics['Accuracy']:.4f}  "
    f"|  Pair-F1={struct_metrics['Pair F1']:.4f}  "
    f"Best threshold={best_t:.2f}  "
    f"Mean char acc={np.mean(char_accs):.1f}%"
)
fig.text(0.5, 0.01, summary, ha="center", color=ACCENT2,
         fontsize=10, fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.4", facecolor=CARD_BG, edgecolor=ACCENT2, lw=1))

plt.savefig("rna_results.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG, edgecolor="none")
print("\n Saved → rna_results.png")

# ─────────────────────────────────────────────
# 14.  SAVE
# ─────────────────────────────────────────────
model.save("rna_transformer_final_working.keras")
print(" Saved → rna_transformer_final_working.keras")

print("\n═══════════════════════════════════════════")
print("  FINAL METRICS")
print("═══════════════════════════════════════════")
print(f"  Accuracy   : {metrics['Accuracy']:.4f}")
print(f"  F1 Score   : {metrics['F1']:.4f}")
print(f"  Precision  : {metrics['Precision']:.4f}")
print(f"  Recall     : {metrics['Recall']:.4f}")
print(f"  Pair F1    : {struct_metrics['Pair F1']:.4f}")
print(f"  Exact match: {struct_metrics['Exact match %']:.2f}%")
print(f"  Mean char  : {np.mean(char_accs):.1f}%")
print("═══════════════════════════════════════════")