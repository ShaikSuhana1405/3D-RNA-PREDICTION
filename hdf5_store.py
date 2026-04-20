import h5py

class HDF5Store:
    def __init__(self, filename):
        self.file = h5py.File(filename, "a")

        # Detect existing samples
        self.count = len(self.file.keys())

    def add_sample(self, sample):
        grp = self.file.create_group(f"sample_{self.count}")

        # Store sequence safely
        grp.create_dataset("sequence", data=sample["sequence"].encode())

        # Store coordinates
        grp.create_dataset("coords", data=sample["coords"])

        self.count += 1

    def close(self):
        self.file.close()