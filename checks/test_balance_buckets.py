import unittest
from fractions import Fraction
from fizgig.dataset.balance_buckets import (exposure_budget, exposure_weights, padded_epoch, selected_mode,
                                           balanced_window, logical_batches)


class BalanceBucketsTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(selected_mode(), 'standard')
        self.assertEqual(selected_mode(False), 'off')
        self.assertEqual(selected_mode(True, True), 'smart')
        self.assertEqual(selected_mode(False, False, True), 'balance')
        with self.assertRaises(ValueError):
            selected_mode(True, True, True)

    def test_budget(self):
        p = exposure_budget([1, 2, 3, 4, 5, 6, 7, 8], 4, 20)
        self.assertEqual((p.original, p.padded, p.batches_per_epoch), (36, 48, 12))
        self.assertEqual((p.full_epochs, p.final_batches, p.total_batches), (15, 0, 180))
        p = exposure_budget([1, 2, 6], 4, 1)
        self.assertEqual((p.full_epochs, p.final_batches), (0, 3))
        self.assertEqual(p.effective_epochs, Fraction(3, 4))
        self.assertLess(p.total_batches * 4 - p.original, 4)

    def test_padding_rotation(self):
        items = list('abcdef')
        out = [padded_epoch(items, 4, e, key=str) for e in range(3)]
        self.assertTrue(all(len(x) == 8 and set(x) == set(items) for x in out))
        self.assertEqual([x[6:] for x in out], [list('ab'), list('cd'), list('ef')])
        self.assertEqual(padded_epoch(['x'], 4, 0, key=str), ['x'] * 4)
        self.assertEqual(items, list('abcdef'))
        self.assertEqual(padded_epoch(items[::-1], 4, 1, key=str), out[1])

    def test_weights_across_buckets(self):
        buckets = [list('a'), list('bbcd'), list('efghi')]
        padded = [padded_epoch(b, 4, 0, key=str) for b in buckets]
        n, p = sum(map(len, buckets)), sum(map(len, padded))
        sums = {}
        for original, after in zip(buckets, padded):
            for k, w in zip(after, exposure_weights(original, after, key=str, global_original=n, global_padded=p)):
                sums[k] = sums.get(k, 0) + w
        self.assertEqual(sum(sums.values()), p)
        self.assertEqual(sums['b'], 2 * Fraction(p, n))
        self.assertTrue(all(w == Fraction(p, n) for k, w in sums.items() if k != 'b'))

    def test_continuous_windows(self):
        buckets = {(1, 1): list('a'), (2, 2): list('bc'), (3, 3): list('defghi')}
        self.assertEqual(logical_batches([1, 2, 6], 4), 3)
        a = balanced_window(buckets, 4, 0, 42, key=str)
        b = balanced_window(buckets, 4, 1, 42, key=str)
        self.assertEqual(len(a), 3)
        self.assertTrue(all(len(items[start:start+4]) == 4 for _, items, start, _ in a+b))
        self.assertEqual(set(k for _, items, start, _ in a+b for k in items[start:start+4]), set('abcdefghi'))
        self.assertEqual(b, balanced_window(dict(reversed(list(buckets.items()))), 4, 1, 42, key=str))
        self.assertEqual(buckets[(1, 1)], ['a'])

    def test_multi_epoch_budget_matches_live_windows(self):
        buckets = {(1, 1): list('ab'), (2, 2): list('cde')}
        p = exposure_budget([2, 3], 4, 10)
        self.assertEqual(p.batches_per_logical_epoch, 2)
        self.assertEqual((p.full_epochs, p.final_batches, p.total_batches, p.extra_slots), (10, 0, 20, 30))
        self.assertLessEqual(p.extra_slots, (p.batch_size - 1) * p.requested_epochs)
        live = [row for epoch in range(10) for row in balanced_window(buckets, 4, epoch, 42, key=str)]
        self.assertEqual(len(live), p.total_batches)
        self.assertEqual(sum(len(items[start:start+4]) for _, items, start, _ in live),
                         p.original * p.requested_epochs + p.extra_slots)

    def test_no_padding_and_invalid(self):
        p = exposure_budget([4, 8], 4, 3)
        self.assertEqual((p.full_epochs, p.final_batches), (3, 0))
        self.assertEqual(padded_epoch(list('abcd'), 4, 0, key=str), list('abcd'))
        with self.assertRaises(ValueError):
            exposure_budget([0], 4, 1)
        with self.assertRaises(ValueError):
            exposure_weights(['a'], ['b'], key=str, global_original=1, global_padded=4)


if __name__ == '__main__':
    unittest.main()
