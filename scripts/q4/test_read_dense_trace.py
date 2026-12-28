import unittest

from read_dense_trace import parse


def header(i, count, mode="direct"):
    return (f"q4-dense invocation={i} device=0 mode={mode} request=unknown phase=unknown "
            f"ubatch=unknown split=unknown graph_id=unknown selections={count}\n")


def node(i, index, path="mmq"):
    return (f"q4-dense invocation={i} node={index} path={path} "
            "weight_type=8 k=2048 m=512 n=56\n")


class DenseReader(unittest.TestCase):
    def test_interleaved(self):
        groups = parse([header(2, 1, "capture"), header(1, 2), node(1, 4),
                        "unrelated log\n", node(2, 4, "split_mmvq"),
                        header(3, 0, "replay"), node(1, 9, "other")])
        self.assertEqual([g["mode"] for g in groups], ["direct", "capture", "replay"])
        self.assertEqual([n["node"] for n in groups[0]["nodes"]], [4, 9])
        self.assertEqual(groups[1]["nodes"][0]["path"], "split_mmvq")
        self.assertEqual(groups[2]["nodes"], [])
        for group in groups:
            for key in ("request", "phase", "ubatch", "split", "graph_id"):
                self.assertEqual(group[key], "unknown")

    def test_boundaries(self):
        for lines in [[], [node(1, 2)], [header(1, 0)]*2, [header(2, 0)],
                      [header(1, 0), header(3, 0)], [header(1, 1), node(2, 1)],
                      [header(1, 1), header(2, 0)], [header(1, 0), node(1, 1)],
                      [header(1, 1, "replay")], [header(1, 0, "replay"), node(1, 2)],
                      [header(1, 2), node(1, 3), node(1, 3)],
                      [header(1, 2), node(1, 3), node(1, 2)]]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                parse(lines)

    def test_invalid_records(self):
        for line in [node(1, 1)[:-1], node(1, 1)[:-4], node(1, 1, "unknown"),
                     node(1, -1), node(1, 1 << 31), node(1, 1).replace("n=56", "n=0"),
                     node(1, 1).replace("k=2048", f"k={1 << 63}")]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse([header(1, 1), line])
        for line in [header(1, 0)[:-1], header(1, 0).replace("phase=unknown", "phase=prefill")]:
            with self.assertRaises(ValueError):
                parse([line])
