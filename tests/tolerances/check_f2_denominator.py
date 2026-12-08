#!/usr/bin/env python3
"""Checker of tests/tolerances/f2_denominator.yaml (stdlib only; the F2 denominator census of lane m1b-tolerances).

  python3 tests/tolerances/check_f2_denominator.py tests/tolerances/f2_denominator.yaml external/swan4151/swan4151 [features.yaml]

Checks: ASCII, one row per line, required fields, unique (id, value), the stated totals equal the counted rows, every
cited file:line exists in the pinned SWAN 41.51 source, every KEYWIS keyword of the parser (swanpre1.ftn, swanpre2.ftn)
is in a row or in not_features, and -- when a features.yaml is given (it lives on lane/m1a-transport) -- every
(id, value) pair of it is a row of the census.  Exit 1 on any failure.
"""
import os
import re
import sys

path, src = sys.argv[1:3]
feat = sys.argv[3] if len(sys.argv) > 3 else None
raw = open(path, 'rb').read()
ok = True


def fail(msg):
    global ok
    ok = False
    print('FAIL', msg)


try:
    text = raw.decode('ascii')
except UnicodeDecodeError as e:
    fail('non-ASCII: %s' % e)
    text = raw.decode('ascii', 'replace')
if '\t' in text:
    fail('tab found')
if not text.endswith('\n') or text.endswith('\n\n'):
    fail('file must end with exactly one newline')
lines = text.split('\n')[:-1]
for i, ln in enumerate(lines, 1):
    if ln != ln.rstrip():
        fail('trailing whitespace line %d' % i)


def parse_flow(s):
    """parse '{k: v, k: "str", k: [a, b]}' -> dict (hand-rolled, only the subset this file uses)"""
    assert s[0] == '{' and s[-1] == '}', s[:40]
    i, n, d = 1, len(s) - 1, {}
    while i < n:
        m = re.match(r'\s*([a-z_]+): ', s[i:])
        assert m, 'key expected at: ' + s[i:i + 40]
        k = m.group(1)
        i += m.end()
        if s[i] == '"':
            j = s.index('"', i + 1)
            v = s[i + 1:j]
            i = j + 1
        elif s[i] == '[':
            j = s.index(']', i)
            inner = s[i + 1:j].strip()
            v = [x.strip() for x in inner.split(',')] if inner else []
            i = j + 1
        else:
            m2 = re.match(r'[^,}]+', s[i:])
            v = m2.group(0).strip()
            i += m2.end()
        assert k not in d, 'duplicate key ' + k
        d[k] = v
        if i < n:
            assert s[i] == ',', 'comma expected at: ' + s[i:i + 40]
            i += 1
    return d


section, group = None, None
rows, nf, oq, counting = [], [], [], {}
for i, ln in enumerate(lines, 1):
    if not ln or ln.lstrip().startswith('#'):
        continue
    m = re.match(r'^([a-z_]+):(.*)$', ln)
    if m:
        section = m.group(1)
        group = None
        continue
    if section == 'counting':
        m = re.match(r'^  ([a-z_]+): (.*)$', ln)
        assert m, ln
        counting[m.group(1)] = m.group(2)
        continue
    if section == 'groups':
        m = re.match(r'^  ([a-z_]+):$', ln)
        if m:
            group = m.group(1)
            continue
        assert ln.startswith('    - {') and ln.endswith('}'), 'line %d not a one-line row' % i
        d = parse_flow(ln[6:])
        d['_group'], d['_line'] = group, i
        rows.append(d)
        continue
    if section in ('not_features', 'open_questions'):
        assert ln.startswith('  - {') and ln.endswith('}'), 'line %d' % i
        (nf if section == 'not_features' else oq).append(parse_flow(ln[4:]))
        continue
    fail('unexpected line %d: %s' % (i, ln[:60]))

req = ['id', 'value', 'command', 'option', 'source', 'suite_fixture']
seen = {}
per_group = {}
cases = [c.strip() for c in counting['suite_cases'].strip('[]').split(',')]
nfix = 0
for d in rows:
    for k in req:
        if k not in d:
            fail('row line %d lacks %s' % (d['_line'], k))
    key = (d['id'], d['value'])
    if key in seen:
        fail('duplicate (id, value) %s lines %d and %d' % (key, seen[key], d['_line']))
    seen[key] = d['_line']
    per_group[d['_group']] = per_group.get(d['_group'], 0) + 1
    for c in d['suite_fixture']:
        if c not in cases:
            fail('unknown case %s line %d' % (c, d['_line']))
    nfix += 1 if d['suite_fixture'] else 0
    if not re.search(r'[A-Za-z0-9_.]+\.(ftn90|ftn):\d+', d['source']):
        fail('row line %d has no file:line source: %s' % (d['_line'], d['source']))
total = len(rows)
stated = int(counting['total_rows'])
stated_pg = dict((k.strip(), int(v)) for k, v in (x.split(':') for x in counting['rows_per_group'].strip('{}').split(',')))
if stated != total:
    fail('total_rows stated %d, counted %d' % (stated, total))
if stated_pg != per_group:
    fail('rows_per_group stated %s, counted %s' % (stated_pg, per_group))
if int(counting['rows_with_suite_fixture']) != nfix:
    fail('rows_with_suite_fixture stated %s counted %d' % (counting['rows_with_suite_fixture'], nfix))
nquant = sum(1 for d in rows if d['id'] == 'output.quantity')
if int(counting['output_quantity_rows']) != nquant:
    fail('output_quantity_rows mismatch')
print('rows total %d; per group %s; output quantities %d; with fixture %d; not_features %d; open_questions %d'
      % (total, per_group, nquant, nfix, len(nf), len(oq)))

# every cited file:line must exist in the source tree (line within the file)
flen = {}
bad = 0
for d in rows + nf + oq:
    for f, a in re.findall(r'([A-Za-z0-9_]+\.(?:ftn90|ftn|pl)):(\d+)', d['source'] + ' ' + d.get('note', '') + ' ' + d.get('reason', '')):
        p = os.path.join(src, f)
        if not os.path.exists(p):
            fail('cited file missing: ' + f)
            continue
        if f not in flen:
            flen[f] = sum(1 for _ in open(p, encoding='latin-1'))
        if int(a) > flen[f]:
            bad += 1
            fail('cited line beyond file: %s:%s' % (f, a))
print('cited files %d, all cited lines within their files: %s' % (len(flen), bad == 0))

# keyword coverage
def sig_tokens(s):
    out = set()
    for t in re.findall(r'[A-Za-z0-9_]+', s):
        if re.match(r'^[A-Z0-9_]+$', t):
            out.add(t)
        else:
            m = re.match(r'^[A-Z0-9_]+', t)
            if m:
                out.add(m.group(0))
    return out


have = set()
for d in rows:
    have |= sig_tokens(d['command'])
nf_kw = set()
for d in nf:
    nf_kw |= set(d['keywords'].split())


def keywis(files):
    found = {}
    for f in files:
        for i, ln in enumerate(open(os.path.join(src, f), encoding='latin-1'), 1):
            for k in re.findall(r"KEYWIS *\( *'([^']*)' *\)", ln, flags=re.I):
                found.setdefault(k.strip(), []).append('%s:%d' % (f, i))
    return found


for label, files in (('required (swanpre1, swanpre2, swanmain)', ['swanpre1.ftn', 'swanpre2.ftn', 'swanmain.ftn']),
                     ('extended (+ ocpmix, ocpcre)', ['swanpre1.ftn', 'swanpre2.ftn', 'swanmain.ftn', 'ocpmix.ftn', 'ocpcre.ftn'])):
    found = keywis(files)
    in_rows = [k for k in found if k in have]
    in_nf = [k for k in found if k not in have and k in nf_kw]
    left = [k for k in found if k not in have and k not in nf_kw]
    print('KEYWIS %s: distinct %d; in rows %d; in not_features %d; leftover %d' % (label, len(found), len(in_rows), len(in_nf), len(left)))
    for k in sorted(left):
        print('   LEFTOVER', k, found[k][:3])
        ok = False

# features.yaml (id, value) pairs
if feat is None:
    print('features.yaml not given: subset check skipped')
else:
    pairs = re.findall(r'\{id: ([a-z_.]+), value: ("[^"]*"|[^,]+),', open(feat).read())
    miss = [(a, b.strip('"')) for a, b in pairs if (a, b.strip('"')) not in seen]
    print('features.yaml pairs %d; not mapped %d %s' % (len(pairs), len(miss), miss))
    if miss or not pairs:
        ok = False
print('RESULT', 'OK' if ok else 'NOT OK')
sys.exit(0 if ok else 1)
