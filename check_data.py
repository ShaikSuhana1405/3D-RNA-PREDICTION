import h5py

f = h5py.File("rna_dataset.h5", "r")

print("Total samples:", len(f.keys()))

# Print one sample
for key in f.keys():
    print("Sample:", key)
    print("Sequence:", f[key]["sequence"][()])
    print("Coords shape:", f[key]["coords"].shape)
    break

f.close()