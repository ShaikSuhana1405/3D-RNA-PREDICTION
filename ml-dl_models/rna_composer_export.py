# rna_composer_export.py
# ─────────────────────────────────────────────────────────────────────────────
# Loads saved model, validates predictions, writes RNAComposer-ready FASTA.
# RNAComposer: https://rnacomposer.cs.put.poznan.pl
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Layer
import warnings

# auto-select serializable decorator based on TF version
try:
    _register = tf.keras.saving.register_keras_serializable
except AttributeError:
    _register = tf.keras.utils.register_keras_serializable
warnings.filterwarnings("ignore")

from data_loader import load_data
from utils import prepare_X


# ─────────────────────────────────────────────────────────────────────────────
# 1.  CUSTOM CLASSES — registered BEFORE load_model()
#
#  Keras .keras format stores class names. On load it looks each name up in
#  a registry. Without @register_keras_serializable() custom classes are
#  not in the registry → TypeError: Could not locate class 'TransformerBlock'.
#
#  The decorator + get_config() is the official fix.
#  The custom_objects={} kwarg in load_model() is the belt-and-suspenders
#  fallback that handles edge cases in some Keras versions.
# ─────────────────────────────────────────────────────────────────────────────
@_register()
class TransformerBlock(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim    = embed_dim
        self.num_heads    = num_heads
        self.ff_dim       = ff_dim
        self.dropout_rate = dropout_rate
        self.att   = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads
        )
        self.ffn   = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim)
        ])
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = Dropout(dropout_rate)
        self.drop2 = Dropout(dropout_rate)

    def call(self, x, training=False):
        attn = self.att(x, x, training=training)
        x    = self.norm1(x + self.drop1(attn, training=training))
        return self.norm2(x + self.drop2(self.ffn(x), training=training))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "embed_dim":    self.embed_dim,
            "num_heads":    self.num_heads,
            "ff_dim":       self.ff_dim,
            "dropout_rate": self.dropout_rate,
        })
        return cfg


@_register()
class PairwiseLayer(Layer):
    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units  = units
        self.dense1 = Dense(units, activation="relu")
        self.dense2 = Dense(units // 2, activation="relu")
        self.out    = Dense(1)

    def call(self, x):
        n    = tf.shape(x)[1]
        xi   = tf.tile(tf.expand_dims(x, 2), [1, 1, n, 1])
        xj   = tf.tile(tf.expand_dims(x, 1), [1, n, 1, 1])
        diff = tf.abs(xi - xj)
        pair = tf.concat([xi, xj, diff], axis=-1)
        out  = self.out(self.dense2(self.dense1(pair)))
        out  = tf.squeeze(out, axis=-1)
        out  = (out + tf.transpose(out, [0, 2, 1])) / 2.0
        return tf.sigmoid(out)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


# ─────────────────────────────────────────────────────────────────────────────
# 2.  VALID DOT-BRACKET HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def is_valid_dotbracket(s):
    depth = 0
    for c in s:
        if   c == "(": depth += 1
        elif c == ")":
            depth -= 1
            if depth < 0: return False
        elif c != ".":  return False
    return depth == 0


def matrix_to_dotbracket_valid(mat, threshold=0.5):
    """
    Greedy non-crossing selection → valid, balanced, pseudoknot-free string.
    """
    n = mat.shape[0]
    candidates = sorted(
        [(mat[i][j], i, j)
         for i in range(n) for j in range(i + 1, n)
         if mat[i][j] >= threshold],
        reverse=True
    )

    def crosses(i, j, a, b):
        return (i < a < j < b) or (a < i < b < j)

    selected, used = [], set()
    for _, i, j in candidates:
        if i in used or j in used:
            continue
        if all(not crosses(i, j, a, b) for a, b in selected):
            selected.append((i, j))
            used.add(i); used.add(j)

    res = ["."] * n
    for i, j in selected:
        res[i] = "("
        res[j] = ")"
    result = "".join(res)
    assert is_valid_dotbracket(result), f"Bug: invalid output → {result}"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SEQUENCE DECODER  (int → RNA string)
#     0=A  1=U  2=G  3=C  4=padding — adjust if your encoding differs
# ─────────────────────────────────────────────────────────────────────────────
INT_TO_BASE = {0: "A", 1: "U", 2: "G", 3: "C", 4: "N"}

def decode_sequence(int_seq):
    bases = [INT_TO_BASE.get(int(i), "N") for i in int_seq]
    while bases and bases[-1] == "N":
        bases.pop()
    return "".join(bases)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  LOAD DATA + MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...")
seqs, structs = load_data(max_samples=5000)
X = prepare_X(seqs)

print("Loading model...")
model = tf.keras.models.load_model(
    "rna_transformer_final_working.keras",
    custom_objects={                        # belt-and-suspenders fallback
        "TransformerBlock": TransformerBlock,
        "PairwiseLayer":    PairwiseLayer,
    },
    compile=False
)
print("Model loaded OK.")

val_start   = int(len(X) * 0.8)
X_val       = X[val_start:]
structs_val = structs[val_start:]
seqs_val    = seqs[val_start:]

BEST_THRESHOLD = 0.75

# ─────────────────────────────────────────────────────────────────────────────
# 5.  PREDICT + VALIDATE
# ─────────────────────────────────────────────────────────────────────────────
N_SAMPLES = 5
print(f"\nPredicting {N_SAMPLES} samples...")
y_pred = model.predict(X_val[:N_SAMPLES], verbose=0)

results = []
for idx in range(N_SAMPLES):
    rna_seq = (seqs_val[idx].upper().replace("T", "U")
               if isinstance(seqs_val[idx], str)
               else decode_sequence(X_val[idx]))

    seq_len     = len(rna_seq)
    prob_mat    = y_pred[idx][:seq_len, :seq_len]
    true_struct = structs_val[idx]

    pred_struct = matrix_to_dotbracket_valid(prob_mat, threshold=BEST_THRESHOLD)
    pred_struct = pred_struct[:seq_len]

    char_acc = sum(a == b for a, b in zip(pred_struct, true_struct)) / seq_len

    results.append({
        "id":          f"sample_{val_start + idx + 1}",
        "sequence":    rna_seq,
        "pred_struct": pred_struct,
        "true_struct": true_struct,
        "char_acc":    char_acc,
        "valid":       is_valid_dotbracket(pred_struct),
        "seq_len":     seq_len,
    })

# ─────────────────────────────────────────────────────────────────────────────
# 6.  CONSOLE OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*62)
print("  VALIDATED PREDICTIONS")
print("="*62)
for r in results:
    print(f"\n  ID      : {r['id']}")
    print(f"  Length  : {r['seq_len']} nt")
    print(f"  Sequence: {r['sequence']}")
    print(f"  Pred    : {r['pred_struct']}  {'[VALID]' if r['valid'] else '[INVALID]'}")
    print(f"  True    : {r['true_struct']}  {'[VALID]' if is_valid_dotbracket(r['true_struct']) else '[INVALID]'}")
    print(f"  Char acc: {r['char_acc']*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  WRITE RNAComposer FASTA
# ─────────────────────────────────────────────────────────────────────────────
OUT_FILE = "rna_composer_input.fasta"
with open(OUT_FILE, "w") as f:
    for r in results:
        f.write(f">{r['id']}\n{r['sequence']}\n{r['pred_struct']}\n\n")

print(f"\n{'='*62}")
print(f"  Saved -> {OUT_FILE}")
print(f"{'='*62}")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  BEST SAMPLE — ready to paste into RNAComposer
# ─────────────────────────────────────────────────────────────────────────────
best = max(results, key=lambda r: r["char_acc"])
print(f"""
  BEST SAMPLE  (char acc {best['char_acc']*100:.1f}%)
  Paste into RNAComposer > Single sequence prediction
  ----------------------------------------------------------
  >{best['id']}
  {best['sequence']}
  {best['pred_struct']}

  Steps to get PDB:
    1. https://rnacomposer.cs.put.poznan.pl/
    2. Click "Single sequence prediction"
    3. Paste the 3 lines above (>id, sequence, structure)
    4. Click "Compose structure"
    5. Download PDB or mmCIF
""")

print("  Validation summary")
print("  ------------------")
for r in results:
    status = "READY" if r["valid"] else "SKIP -- invalid bracket"
    print(f"  {r['id']}  |  {r['seq_len']} nt  |  "
          f"char acc {r['char_acc']*100:.1f}%  |  {status}")