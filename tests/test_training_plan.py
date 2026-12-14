import tempfile
import unittest
from pathlib import Path
from worker.training_plan import BatchPlan, read_tokens

class TrainingPlanTests(unittest.TestCase):
    def test_global_work_constant_across_world_sizes(self):
        expected = list(range(0, 16*32, 32))
        for world in (1, 2, 4, 8):
            p = BatchPlan(world, 2, 16, 32, 1, 2)
            starts = [s for m in range(p.accumulation) for rank in range(world) for s in p.starts(0,m,rank)]
            self.assertEqual(sorted(starts), expected)
            self.assertEqual(len(set(starts)), 16)
            self.assertEqual(p.measured_tokens, 1024)
            self.assertEqual(p.required_tokens, 1537)

    def test_indivisible_batch_rejected(self):
        with self.assertRaises(ValueError):
            BatchPlan(3,2,16,32,0,2)

    def test_reject_bad_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"tokens.txt"
            p.write_text("0 1 2\n3 4 5\n")
            self.assertEqual(read_tokens(p,6,5),[0,1,2,3,4])
            with self.assertRaises(ValueError):
                read_tokens(p,3,5)
            with self.assertRaises(ValueError):
                read_tokens(p,10,7)
