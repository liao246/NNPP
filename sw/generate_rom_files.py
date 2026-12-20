"""Convert the exported model data into the ROM files used by the RTL.

Run from any folder: python sw/generate_rom_files.py
No extra Python packages are needed. This does not retrain the network.

Lane mapping: neuron = batch * LANES + lane
Weight address within a lane: batch * number_of_inputs + input_index
Bias address within a lane: batch
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "rom"
LANES = 16  # Must match digit_top's LANES parameter.


def read_values(path, count, bits, base=16):
    """Read one integer per line and check its count and unsigned bit pattern."""
    values = [int(line.strip(), base) for line in path.read_text().splitlines()
              if line.strip()]
    if len(values) != count:
        raise ValueError(f"{path.name}: expected {count} values, found {len(values)}")
    if any(value < 0 or value >= 2 ** bits for value in values):
        raise ValueError(f"{path.name}: value does not fit in {bits} bits")
    return values


def write_hex(name, values, bits):
    """Keep signed numbers as their existing two's-complement bit patterns."""
    path = OUTPUT_DIR / name
    digits = (bits + 3) // 4
    path.write_text("".join(f"{value:0{digits}x}\n" for value in values))
    # Read back the actual file to catch formatting or write errors.
    if read_values(path, len(values), bits) != values:
        raise ValueError(f"Read-back verification failed: {name}")


def write_layer(prefix, weights, biases, n_in, n_out):
    batches = (n_out + LANES - 1) // LANES
    for lane in range(LANES):
        lane_weights = []
        lane_biases = []
        for batch in range(batches):
            neuron = batch * LANES + lane
            if neuron < n_out:
                # Exported matrices store a complete neuron row at a time.
                start = neuron * n_in
                lane_weights.extend(weights[start:start + n_in])
                lane_biases.append(biases[neuron])
            else:
                # FC2 still instantiates 16 lanes, but uses only neurons 0..9.
                lane_weights.extend([0] * n_in)
                lane_biases.append(0)

        write_hex(f"{prefix}_lane{lane}_weights.hex", lane_weights, 8)
        write_hex(f"{prefix}_lane{lane}_bias.hex", lane_biases, 32)

    # Reconstruct the original neuron order from the generated lane files.
    # Check every weight and bias, including unused lane padding.
    for lane in range(LANES):
        actual_weights = read_values(
            OUTPUT_DIR / f"{prefix}_lane{lane}_weights.hex", batches * n_in, 8)
        actual_biases = read_values(
            OUTPUT_DIR / f"{prefix}_lane{lane}_bias.hex", batches, 32)
        for address, actual in enumerate(actual_weights):
            batch, input_index = divmod(address, n_in)
            neuron = batch * LANES + lane
            expected = weights[neuron * n_in + input_index] if neuron < n_out else 0
            if actual != expected:
                raise ValueError(f"Weight mapping mismatch: {prefix}, lane {lane}, address {address}")
        for batch, actual in enumerate(actual_biases):
            neuron = batch * LANES + lane
            expected = biases[neuron] if neuron < n_out else 0
            if actual != expected:
                raise ValueError(f"Bias mapping mismatch: {prefix}, lane {lane}, batch {batch}")
    print(f"{prefix}: verified {LANES} lanes, {batches * n_in} weights and {batches} biases per lane")


def main():
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    n_in = meta["N_INPUT"]
    hidden = meta["HIDDEN"]
    n_class = meta["N_CLASS"]
    n_test = meta["NTEST_STORED"]
    # These files are for the current RTL defaults, not an arbitrary network.
    if (n_in, hidden, n_class, n_test, meta["SHIFT1"]) != (196, 64, 10, 20, 11):
        raise ValueError("Metadata differs from the current digit_top defaults; update RTL and generator together.")

    # Validate all inputs before writing output files.
    w1 = read_values(DATA_DIR / "w1.mem", hidden * n_in, 8)
    b1 = read_values(DATA_DIR / "b1.mem", hidden, 32)
    w2 = read_values(DATA_DIR / "w2.mem", n_class * hidden, 8)
    b2 = read_values(DATA_DIR / "b2.mem", n_class, 32)
    pixels = read_values(DATA_DIR / "x_test.mem", n_test * n_in, 8)
    labels = read_values(DATA_DIR / "y_label.txt", n_test, 4, base=10)
    if any(label >= n_class for label in labels):
        raise ValueError("Labels must be digits 0 through 9")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_layer("fc1", w1, b1, n_in, hidden)
    write_layer("fc2", w2, b2, hidden, n_class)
    # Image address = image_index * N_INPUT + pixel_index.
    write_hex("images.hex", pixels, 8)
    write_hex("labels.hex", labels, 4)
    print(f"Verified {n_test} images and labels")
    print(f"Generated 66 ROM files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
