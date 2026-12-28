"""CPU address model for Qwen4 IQ3_XXS gate/up. Does not run CUDA."""
import unittest


def paired_writes(routes, first, second):
    """Model mmvq.cu channel selection. Addresses are in floats or quant blocks."""
    writes = {}
    for channel, slot in enumerate(routes):
        base = first
        if channel >= 8:
            base = second
            channel -= 8
        for row in range(512):
            address = base + channel * 512 + row
            if address in writes:
                raise AssertionError("overlapping output writes")
            # First IQ3_XXS block of the row and first Q8_1 activation block.
            writes[address] = (slot * 4096 + row * 8, 0)
    return writes


def individual_writes(slots, base, activation_channels=1):
    # Independently flatten one [512, 8] output. Each weight block spans 256 inputs.
    writes = {}
    for offset in range(4096):
        route, row = divmod(offset, 512)
        weight_start = (slots[route] * 512 + row) * 2048
        writes[base + offset] = (weight_start // 256, (route % activation_channels) * 64)
    return writes


class ProjectionMapping(unittest.TestCase):
    def test_two_independent_outputs(self):
        gate = [31, 0, 17, 5, 9, 24, 11, 2]
        up = [4, 23, 1, 30, 16, 3, 28, 7]
        for first, second in [(0, 4096), (4096, 0), (128, 10000)]:
            with self.subTest(first=first, second=second):
                expected = individual_writes(gate, first)
                expected.update(individual_writes(up, second))
                self.assertEqual(len(expected), 8192)
                self.assertEqual(paired_writes(gate + up, first, second), expected)

    def test_overlap_control(self):
        with self.assertRaisesRegex(AssertionError, "overlapping"):
            paired_writes(range(16), 0, 4095)


if __name__ == "__main__":
    unittest.main()
