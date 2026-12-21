"""Small scorer negatives and strict receipt checks. No GPU."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import DECKS, E, PIN, require
from plateau import JUMP, MODES, compare_branches, difference, score, summarize
from probes import DIRECTIONS, STEPS
from run import aggregate


def check(path):
    r = E.load_strict(path)
    require(r['oracle_sha256'] == PIN and set(r['decks']) == set(DECKS), 'oracle/decks')
    for name, deck in r['decks'].items():
        g1, p1, dirs = deck['G1'], deck['P1'], deck['directions']
        k = deck['K_stop']
        require(E.exact_equal(g1['bit_diffs'], 0) and g1['verdict'] == 'PASS'
                and k == g1['K_stop'] == p1['K_stop'] == len(p1['natural']), name)
        require(len(p1['prefixes']) == max(60, 2*k)
                and p1['prefixes'][k-1]['PHILIM'] == p1['PHILIM_at_stop'], name)
        require(set(dirs) == set(DIRECTIONS) and len(deck['roi_nodes']) == len(deck['HS']) > 0, name)
        for i, key in enumerate(DIRECTIONS):
            dr = dirs[key]
            require(len(dr['steps']) == len(STEPS) and dr['v'][dr['peak']] == 1, key)
            for h, row in zip(STEPS, dr['steps']):
                require(row['h'] == h * (.1 if i == 5 else 1.)
                        and row['denominator'] == row['plus'] - row['minus'] == row['delta_theta'][dr['peak']]
                        and row['plus'] > dr['theta'] > row['minus'], key)
                if i < 4:
                    require(len(row['rebuilds']) == 2 and all(e['fresh_words'] > 0 and E.exact_equal(e['fresh_diffs'], 0)
                                                             for e in row['rebuilds']), key)
                for side in ('plus', 'minus'):
                    require(row['fixed'][side]['K'] == k, key)
            for mode in MODES:
                series = [row[mode] for row in dr['steps']]
                for qty in (['HS2', 'HS', 'DISSURF'] if name == DECKS[1] else ['HS2']):
                    for row, obs in zip(dr['steps'], series):
                        y = obs['loss'][qty]
                        require(y['d'] == y['plus'] - y['minus'] and y['slope'] == y['d']/row['denominator']
                                and y['signal'] == abs(y['d'])/(32*y['ULP_sum'])
                                and y['resolved'] is (y['signal'] > 1.), key)
                    require(E.exact_equal(dr[mode][qty], summarize(series, qty)), key)
            require(dr['verdict'] == dr['fixed']['HS2']['verdict'], key)
        for mode in MODES:
            for field, attr in [('numerical', 'verdict'), ('counter_screen', 'counter_screen')]:
                require(E.exact_equal(deck['P2'][mode][field], score(dirs, mode, attr)), name)
        require(deck['verdict'] == deck['P2']['fixed']['numerical']['verdict'], name)
    require(r['numerical_P2'] == aggregate(r['decks'], 'numerical')
            and r['counter_screen'] == aggregate(r['decks'], 'counter_screen'), 'aggregate')
    print('strict receipt checked', r['commit'], r['numerical_P2'], r['counter_screen'])


class TestScoring(unittest.TestCase):
    def test_window(self):
        def probe(slopes, jump=(), low=()):
            return summarize([dict(loss={'q': dict(slope=x, resolved=i not in low)}, jump_flags=i in jump)
                              for i, x in enumerate(slopes)], 'q')
        self.assertEqual(probe([1]*6)['no_jump_starts'], [0, 1, 2, 3])
        self.assertEqual(probe([1]*6, jump=[1, 4])['counter_screen'], 'INCONCLUSIVE')
        self.assertEqual(probe([1]*6, low=[2, 3])['verdict'], 'INCONCLUSIVE')
        self.assertEqual(probe([1, 1.04, 1.08]*2)['verdict'], 'INCONCLUSIVE')
        self.assertEqual(probe([1, -1]*3)['verdict'], 'FAIL')
        with self.assertRaises(ValueError):
            probe([1]*5)

    def test_ulp(self):
        self.assertFalse(difference((32., .5), (0., .5), .1)['resolved'])
        self.assertTrue(difference((33., .5), (0., .5), .1)['resolved'])
        with self.assertRaises(ValueError):
            difference((33., .5), (0., .5), 0.)

    def test_cancellation(self):
        def series(a, b):
            return [dict(stop=False, tables={}, counters={**dict.fromkeys(JUMP, 0), 'triad_active': n})
                    for n in (a, b)]
        center = series(1, 1)
        flags, deltas = compare_branches(center, series(0, 2), series(0, 2), [0, 0])
        self.assertFalse(deltas)
        self.assertIn('triad_active', flags)

    def test_scalar_exclusion(self):
        ds = {key: {'fixed': {'HS2': {'verdict': 'PASS' if i in (0, 4, 5) else 'FAIL'}}}
              for i, key in enumerate(DIRECTIONS)}
        self.assertEqual(score(ds, 'fixed')['verdict'], 'INCONCLUSIVE')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        check(Path(sys.argv.pop()))
    unittest.main()
