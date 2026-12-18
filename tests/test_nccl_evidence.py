import unittest

from gpuqual.nccl_evidence import MAX_CHARS, parse_nccl_table

# Entire table fabricated for parser tests. No actual benchmark values.
HEADER = """# out-of-place in-place
# size count type redop root time algbw busbw #wrong time algbw busbw #wrong
# (B) (elements) (us) (GB/s) (GB/s) (us) (GB/s) (GB/s)
"""
ROW = "16 4 float sum -1 2.00 0.01 0.02 0 3.00 0.02 0.03 0"
ROW2 = "32 8 float sum -1 4.00 0.01 0.02 0 5.00 0.02 0.03 0"


def parse(rows=ROW, *, collective="all_reduce", fixture=True, header=HEADER):
    return parse_nccl_table(header + rows, collective=collective, fixture=fixture)


def replace_column(index, value):
    columns = ROW.split()
    columns[index] = value
    return " ".join(columns)


class NcclEvidenceTests(unittest.TestCase):
    def test_separate_modes_units_and_fixture_gate(self):
        result = parse(ROW + "\n" + ROW2)
        self.assertEqual(result["status"], "synthetic_fixture_parsed")
        self.assertEqual(result["reported_correctness"], "passed")
        self.assertFalse(result["publication_eligible"])
        self.assertEqual([row["size_bytes"] for row in result["rows"]], [16, 32])
        row = result["rows"][0]
        self.assertEqual(row["out_of_place"]["time_us"], 2.0)
        self.assertEqual(row["out_of_place"]["algorithm_bandwidth_gb_s"], 0.01)
        self.assertEqual(row["out_of_place"]["bus_bandwidth_gb_s"], 0.02)
        self.assertEqual(row["in_place"]["time_us"], 3.0)

    def test_real_label_never_publishable(self):
        result = parse(fixture=False)
        self.assertEqual(result["status"], "structurally_parsed_unreviewed")
        self.assertFalse(result["publication_eligible"])

    def test_collective_variants(self):
        for collective, row in (
            ("all_gather", replace_column(3, "none")),
            ("reduce_scatter", ROW),
        ):
            with self.subTest(collective=collective):
                self.assertEqual(parse(row, collective=collective)["collective"], collective)

    def test_failed_correctness_preserved(self):
        result = parse(replace_column(8, "2"))
        self.assertEqual(result["reported_correctness"], "failed")
        self.assertEqual(result["rows"][0]["out_of_place"]["wrong_elements"], 2)
        self.assertFalse(result["publication_eligible"])

    def test_missing_validation_is_never_passed(self):
        result = parse(replace_column(12, "N/A"))
        self.assertEqual(result["reported_correctness"], "not_checked")
        self.assertIsNone(result["rows"][0]["in_place"]["wrong_elements"])
        self.assertFalse(result["publication_eligible"])

    def test_failure_dominates_unchecked(self):
        row = replace_column(8, "2").rsplit(" ", 1)[0] + " N/A"
        self.assertEqual(parse(row)["reported_correctness"], "failed")

    def test_invalid_numeric_fields(self):
        for index, value in ((0, "-1"), (0, "0"), (1, "5"), (1, "1.0"),
                             (5, "NaN"), (5, "0"), (5, "1e999"),
                             (6, "-1"), (7, "N/A"), (8, "-1"), (12, "2.5"),
                             (0, "18446744073709551616")):
            with self.subTest(index=index, value=value):
                with self.assertRaises(ValueError):
                    parse(replace_column(index, value))

    def test_missing_or_malformed_rows(self):
        for rows in ("", ROW.rsplit(" ", 1)[0], ROW + " extra",
                     ROW + "\n# unrelated footer", ROW + "\n" + ROW,
                     ROW2 + "\n" + ROW):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                parse(rows)

    def test_unsupported_header_layout_or_units(self):
        for header in (HEADER.replace("(us)", "(ms)"), HEADER.replace("in-place", "other"),
                       HEADER.replace("#wrong", "errors"), ""):
            with self.subTest(header=header), self.assertRaises(ValueError):
                parse(header=header)

    def test_unsupported_metadata(self):
        for row, collective, fixture in (
            (replace_column(2, "half"), "all_reduce", True),
            (replace_column(3, "none"), "all_reduce", True),
            (replace_column(4, "0"), "all_reduce", True),
            (ROW, "send_recv", True),
            (ROW, "all_reduce", 1),
        ):
            with self.subTest(collective=collective, fixture=fixture), self.assertRaises(ValueError):
                parse(row, collective=collective, fixture=fixture)

    def test_bounded_input(self):
        with self.assertRaises(ValueError):
            parse_nccl_table(" " * (MAX_CHARS + 1), collective="all_reduce", fixture=True)


if __name__ == "__main__":
    unittest.main()
