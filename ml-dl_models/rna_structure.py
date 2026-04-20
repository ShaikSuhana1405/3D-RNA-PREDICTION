import subprocess

def get_structure(sequence):
    try:
        process = subprocess.Popen(
            ["RNAfold"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        output, _ = process.communicate(sequence + "\n")

        lines = output.strip().split("\n")

        if len(lines) >= 2:
            structure = lines[1].split(" ")[0]
            return structure

    except Exception as e:
        print("Error:", e)

    return None