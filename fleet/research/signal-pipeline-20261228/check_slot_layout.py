"""Offline size checks for the GSQ-RCO manifest and a 40-layer cache."""
BUDGET = 4500 * 1024**2
STRIDE = 560560
# GGML block bytes and projection counts for blocks 0 through 39.
TYPES = {"IQ3_S": (110, 44), "IQ3_XXS": (98, 5), "IQ2_S": (82, 28),
         "IQ2_XS": (74, 19), "IQ2_XXS": (66, 21), "IQ1_S": (50, 3)}


def check():
    slots = BUDGET // STRIDE
    split_slots = 15 * (BUDGET // (4096 * (10*98 + 3*110 + 2*136)))
    matched = 0
    for name, (block, count) in TYPES.items():
        size = 4096 * block
        selected = 4096 * (110 if name == "IQ3_S" else 98)
        if selected == size:
            matched += count
        for width in (512, 2048):
            row = width // 256 * block
            align = STRIDE % block != 0
            step = row if align else STRIDE
            if step % block or (align and not 64 <= step <= STRIDE - size):
                raise ValueError((name, width, "invalid channel stride"))
            for slot in range(slots):
                base = slot * STRIDE
                channel = (base + step - 1) // step
                if not base <= channel * step <= base + STRIDE - size:
                    raise ValueError((name, width, slot))
    total = sum(n for _, n in TYPES.values())
    if (matched, total, slots, split_slots) != (49, 120, 8417, 10920):
        raise ValueError("unexpected layout")
    print(f"Split size matches {matched}/{total} at {split_slots} slots")
    print(f"Unsplit size and alignment checks passed for all types at {slots} slots")


if __name__ == "__main__":
    check()
