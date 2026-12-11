"""Exact test inventory for docs/TESTING.md: passed / failed / skipped / not executed, per file.

    python scripts/test_inventory.py

pytest reports a module that is skipped at import (e.g. because FastAPI is not installed) as ONE
skipped entry and never collects its tests. This script counts those tests statically, expanding
@pytest.mark.parametrize, so they appear as "not executed" with their real number.
"""
import ast
import collections
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARAM_SIZES = {'MODEL_NAMES': 5, 'REQUIRED_MODELS': 5}


def static_cases(path):
    n = 0
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'):
            mult = 1
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, 'attr', '') == 'parametrize':
                    arg = d.args[1]
                    mult *= PARAM_SIZES[arg.id] if isinstance(arg, ast.Name) else len(arg.elts)
            n += mult
    return n


def main():
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / 'junit.xml'
        subprocess.run([sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '-q', f'--junitxml={xml}'], cwd=ROOT,
                       capture_output=True)
        root = ET.parse(xml).getroot()
    per = collections.defaultdict(collections.Counter)
    reasons = collections.defaultdict(set)
    module_skipped = {}
    for tc in root.iter('testcase'):
        cls, name = tc.get('classname', ''), tc.get('name', '')
        if not cls and name.startswith('tests.'):  # module skipped at import
            sk = tc.find('skipped')
            module_skipped[name.split('.')[-1]] = sk.get('message', '') if sk is not None else ''
            continue
        f = cls.split('.')[1] if cls.startswith('tests.') else cls
        for status, tag in (('failed', 'failure'), ('failed', 'error'), ('skipped', 'skipped')):
            el = tc.find(tag)
            if el is not None:
                per[f][status] += 1
                reasons[f].add((el.get('message') or '').split('\n')[0][:70])
                break
        else:
            per[f]['passed'] += 1
    total = collections.Counter()
    print(f"{'file':<34}{'passed':>7}{'failed':>7}{'skipped':>8}{'not executed':>13}  reason")
    for path in sorted((ROOT / 'tests').glob('test_*.py')):
        f = path.stem
        c = per.get(f, collections.Counter())
        notexec = static_cases(path) if f in module_skipped else 0
        reason = module_skipped.get(f) or '; '.join(sorted(r for r in reasons[f] if r))
        print(f"{f:<34}{c['passed']:>7}{c['failed']:>7}{c['skipped']:>8}{notexec:>13}  {reason[:80]}")
        total.update(passed=c['passed'], failed=c['failed'], skipped=c['skipped'], not_executed=notexec)
    print(f"{'TOTAL':<34}{total['passed']:>7}{total['failed']:>7}{total['skipped']:>8}{total['not_executed']:>13}"
          f"  = {sum(total.values())} test cases")


if __name__ == '__main__':
    main()
