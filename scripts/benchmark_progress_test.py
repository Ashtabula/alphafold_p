import unittest
from unittest import mock
from scripts.benchmark_progress import backend_plan, runtime_counts, compare_pair, Pulse


class BenchmarkProgressTest(unittest.TestCase):
    def test_backend_plan(self):
        self.assertEqual(backend_plan('both','darwin'),('gpu','npu'))
        self.assertEqual(backend_plan('both','darwin',True),('npu',))
        self.assertEqual(backend_plan('gpu','linux'),('gpu',))
        with self.assertRaises(ValueError): backend_plan('both','linux')

    def test_observed_counts(self):
        rt=mock.Mock(call_counts={'main/fused_block':3,'extra/fused_extra_block':2},surgical_main_stack=mock.Mock(executed_layers=48))
        self.assertEqual(runtime_counts(mock.Mock(_coreml_runtime=rt)),(51,2))
        self.assertIsNone(runtime_counts(None))

    def test_failed_pair_does_not_report_speedup(self):
        r=compare_pair('GFP',{'status':'PASS'},{'status':'SIGNAL'})
        self.assertEqual(r['status'],'NOT_COMPUTED')
        self.assertNotIn('gpu_over_hybrid_warm_ratio',r)

    def test_progress_is_observed_not_estimated(self):
        counts=mock.Mock(side_effect=[(48,4),(50,5)])
        p=Pulse('test',counts=counts)
        p.set_stage('cold',prediction=True)
        with mock.patch('scripts.benchmark_progress.command',return_value='1024'), mock.patch('scripts.benchmark_progress.swap_status',return_value=None):
            d=p.snapshot()
        self.assertEqual((d['main_blocks_observed'],d['extra_blocks_observed']),(2,1))
        self.assertEqual(d['rss_bytes'],1024*1024)
        self.assertEqual(d['ane_utilization'],'UNMEASURED')


if __name__=='__main__': unittest.main()
