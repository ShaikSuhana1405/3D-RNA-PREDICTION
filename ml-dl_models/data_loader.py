import h5py

from rna_structure import get_structure

def load_data(file="../rna_dataset.h5", max_samples=1000):
    sequences = []
    structures = []

    with h5py.File(file, "r") as f:
        keys = list(f.keys())[:max_samples]

        for key in keys:
            seq = f[key]["sequence"][()].decode("utf-8")

            struct = get_structure(seq)

            if struct:
                sequences.append(seq)
                structures.append(struct)

    return sequences, structures