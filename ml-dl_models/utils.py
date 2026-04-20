import numpy as np

# Sequence encoding
seq_map = {'A':0, 'U':1, 'G':2, 'C':3}

def encode_sequence(seq, max_len=50):
    encoded = [seq_map.get(c, 0) for c in seq]

    encoded = encoded[:max_len]
    encoded += [0] * (max_len - len(encoded))

    return encoded

def prepare_X(sequences):
    return np.array([encode_sequence(s) for s in sequences])


# Structure encoding
struct_map = {'(':0, ')':1, '.':2}

def encode_structure(struct, max_len=50):
    encoded = [struct_map.get(c, 2) for c in struct]

    encoded = encoded[:max_len]
    encoded += [2] * (max_len - len(encoded))

    return encoded

def prepare_y(structures):
    return np.array([encode_structure(s) for s in structures])