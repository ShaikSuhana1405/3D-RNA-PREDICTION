def generate_windows(sequence, coords, window_size=50, step=5):
    samples = []

    for i in range(0, len(sequence) - window_size + 1, step):
        sub_seq = sequence[i:i+window_size]
        sub_coords = coords[i:i+window_size]

        if len(sub_seq) == window_size:
            samples.append({
                "sequence": sub_seq,
                "coords": sub_coords
            })

    return samples