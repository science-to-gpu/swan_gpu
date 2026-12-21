"""Generate RN32 perturbations of the *computational* fields of an accepted cold dispatch."""
import struct
import zlib

import numpy as np

from baseline import BUILD, DECKS, E, execute, require, sha

DIRECTIONS = ('dir0_uniform_wlev', 'dir1_gauss_crest', 'dir2_gauss_trough',
              'dir3_gauss_offshore', 'gamma', 'cfjon')
CENTERS = dict(zip(DECKS, (((30, 5), (36, 15), (10, 15)),
                           ((36, 20), (43, 17), (10, 20)),
                           ((45, 44), (53, 39), (10, 44)))))
STEPS = [0.2 / (2 ** i) for i in range(6)]


class Deck:
    def __init__(self, path, name):
        # src/capsule/capsule.h v1. Keep headers, units, lbound and padding intact.
        # Both the original and emitted capsules undergo native Capsule::load checks.
        self.raw = path.read_bytes()
        self.bounds = {}
        pos = 16
        while self.raw[pos:pos+8] != b'SWGCEND1':
            size, _, nl, ul = struct.unpack_from('<QIII', self.raw, pos+88)
            key = self.raw[pos+120:pos+120+nl].decode('ascii')
            start = pos + 120 + ((nl + ul + 7) & ~7)
            end = start + ((size + 7) & ~7)
            self.bounds[key] = (pos, start, size, end)
            pos = end + 8
        require(pos + 16 == len(self.raw), 'bad capsule length')
        self.name = name
        self.nx = self.integer('MXC')
        self.ny = self.integer('MYC')
        self.idx = self.array('KGRPNT', '<i4') - 1
        self.cd = self.array('COMPDA').reshape(-1, self.integer('MCGRD'))
        self.bot = self.cd[self.integer('JBOTLV')-1]
        self.wlev = self.array('WLEV')
        self.gamma = self.array('PSURF')[1:2]
        self.cfjon = self.array('PBOT')[2:3]
        require(self.wlev.item() == np.float32(0.3 if name == DECKS[2] else 0.), name)
        dep = self.bot + self.wlev
        for key in ('JDP1', 'JDP2', 'JDP3'):
            require(np.array_equal(dep[1:], self.cd[self.integer(key)-1, 1:]), key)
        self.roi = np.flatnonzero((self.idx > 0) & (dep[self.idx] > .26))
        require(len(self.roi) and len(np.unique(self.idx[self.roi])) == len(self.roi), name)

    def array(self, key, dtype='<f4'):
        _, start, size, _ = self.bounds[key]
        return np.frombuffer(self.raw, dtype, size//4, start)

    def integer(self, key):
        return self.array(key, '<i4').item()

    def vector(self, index):
        if index in (0, 4, 5):
            parameter, x = {0: ('WLEV', self.wlev), 4: ('PSURF(2)', self.gamma),
                            5: ('PBOT(3)', self.cfjon)}[index]
            return parameter, x.astype('f8'), np.ones(1), 0
        cx, cy = CENTERS[self.name][index-1]
        nodes = self.roi
        peak = int(self.idx[cy*self.nx + cx])
        v = np.zeros(self.bot.size)
        v[self.idx[nodes]] = np.exp(-.5 * (((nodes % self.nx - cx)/4.)**2 + ((nodes // self.nx - cy)/5.)**2))
        require(v[peak] == 1 and np.count_nonzero(v == 1) == 1, (self.name, index))
        return 'BOTLEV', self.bot.astype('f8'), v, peak

    def write(self, path, index, endpoint):
        changed = {}
        w = self.wlev
        if index < 4:
            cd = self.cd.copy()
            if index == 0:
                w = endpoint
                changed['WLEV'] = w
            bot = endpoint if index else self.bot
            cd[self.integer('JBOTLV')-1, 1:] = bot[1:]
            for key in ('JDP1', 'JDP2', 'JDP3'):
                cd[self.integer(key)-1, 1:] = bot[1:] + w
            changed['COMPDA'] = cd
        else:
            key, i = ('PSURF', 1) if index == 4 else ('PBOT', 2)
            changed[key] = self.array(key).copy()
            changed[key][i] = endpoint.item()
        raw = bytearray(self.raw)
        for key, a in changed.items():
            pos, start, size, end = self.bounds[key]
            require(a.dtype == np.dtype('<f4') and a.nbytes == size, key)
            raw[start:start+size] = a.tobytes()
            struct.pack_into('<I', raw, end, zlib.crc32(memoryview(raw)[pos:end]))
        crcs = b''.join(raw[end:end+4] for _, _, _, end in self.bounds.values())
        struct.pack_into('<I', raw, len(raw)-4, zlib.crc32(crcs))
        path.write_bytes(raw)
        return w.item()


def batch_check(directory, cap, deck, variants, uniform, runs):
    # Compare every depth rebuild via FullPhysEngine::fresh_compare. Independently
    # solve every WLEV endpoint from update 0 none and match the fresh solver.
    lines = [f'create {cap} cuda queue:cta 1 1 {deck.wlev.item()} 0']
    for tag, w in variants.items():
        src = 'none' if uniform else tag + '.swgc'
        lines.extend([f'update 0 {src} {w}', f'fresh 0 {tag}.swgc'])
        if uniform:
            lines += ['init 0 cold', 'solve 0', f'dump 0 {tag}.batch', f'roi 0 {tag}.fields 0 0']
    path = directory / 'batch.plan'
    path.write_text('\n'.join(lines) + '\n')
    raw = E.loads_jsonl_strict(execute(directory, [BUILD / 'batch_fp_tool', path], True))
    require([r['op'] for r in raw] == [line.split()[0] for line in lines], 'batch sequence')
    require(all(r['ok'] is True for r in raw) and raw[0]['admission'] == 'gpu-validated'
            and raw[0]['mutants_compiled'] is False, 'batch refused')
    checks = {}
    pending = iter(raw[1:])
    for tag in variants:
        update, fresh = next(pending), next(pending)
        require(fresh['compared'] > 0 and not fresh['first'] and all(E.exact_equal(fresh[q], 0) for q in
                ('compda', 'dep2', 'kwave', 'cgo', 'sinh2', 'sbot', 'task_state', 'forcing', 'other', 'geom')), fresh)
        checks[tag] = dict(group_crc=update['crc'], fresh_words=fresh['compared'], fresh_diffs=0)
        if uniform:
            _, solve, dump, roi = (next(pending) for _ in range(4))
            r, = solve['receipts']
            natural = runs[tag + '_natural']
            require(r['icond'] == 0 and r['status'] in (0, 1) and r['iterations'] == len(natural)
                    and dump['crc'] == natural[-1]['ac2_crc'] and roi['backend'] == 'cuda', tag)
            f = directory / (tag + '.fields')
            vals = np.fromfile(f, '<u4').reshape(-1, 12)[:, [0, 7]]
            require(vals.tobytes() == (directory / (tag + '_natural.roi')).read_bytes()
                    and (directory / (tag + '.fields.wet')).read_bytes() ==
                    (directory / (tag + '_natural.wet')).read_bytes(), tag)
            checks[tag].update(natural_ac2_sha256=sha(directory / (tag + '.batch')), roi_bit_diffs=0)
    require(len({c['group_crc'] for c in checks.values()}) == len(variants), 'stale groups')
    return checks
