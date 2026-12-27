"""Check the server's snapshot policy without a model, CUDA or a running server."""
import os
from pathlib import Path
import subprocess
import tempfile

from snap_test import bound, keep_snap


def build(exe):
    # Compile the actual standalone function, excluding the server's CUDA dependencies.
    source = (Path(__file__).resolve().parents[1] / 'serve.cpp').read_text()
    start = source.index('bool keep_snap(')
    end = source.index('\n}', start) + 2
    driver = '''
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
''' + source[start:end] + '''
int main() {
  int s, E, every;
  while (std::scanf("%d%d%d", &s, &E, &every) == 3)
    std::putchar(keep_snap(s, E, every) ? '1' : '0');
}
'''
    subprocess.run(['g++', '-std=c++20', '-Wall', '-Werror', '-fsanitize=undefined',
                    '-fno-sanitize-recover=all', '-x', 'c++', '-', '-o', exe],
                   input=driver, text=True, check=True)


def cases():
    for every in (128, 511, 1024, 65536, 100000000):
        for index in range(1, 65):
            s = index * every
            for power in range(3, 18):
                for offset in (-1, 0, 1):
                    E = s + (every << power) + offset
                    if E < 2**31:
                        yield s, E, every


def check(exe):
    rows = list(cases())
    data = ''.join(f'{s} {E} {every}\n' for s, E, every in rows)
    settings = [(None, 0), ('0', 0), ('', 0), ('-10', 0), ('+10', 0), (' 10', 0),
                ('10x', 0), ('2147483648', 0), ('2147483647', 2147483647),
                ('1', 1), ('10', 10), ('031', 31)]
    for value, anchor in settings:
        # The server caches the parsed environment value on the first non-dense call.
        env = os.environ.copy()
        env.pop('DSGB10_SNAP_ANCHOR', None)
        if value is not None:
            env['DSGB10_SNAP_ANCHOR'] = value
        result = subprocess.check_output([exe], input=data, text=True, env=env)
        assert len(result) == len(rows)
        for (s, E, every), actual in zip(rows, result):
            # At distances 8, 16, 32, ... intervals, retain every 2nd, 4th, 8th, ... slot.
            stride = 1 << (((E - s) // every) // 8).bit_length()
            index = s // every
            expected = index % stride == 0 or index == anchor
            assert actual == str(int(expected)), (value, s, E, every, actual, expected)
            assert keep_snap(s, E, every, anchor) == expected, (value, s, E, every)
    assert bound(10240, 40000) == 8192
    assert bound(10239, 40000, anchor=10) == 8192
    assert bound(10240, 40000, anchor=10) == 10240
    assert bound(10240, 40000, thin=False) == 10240
    print(f'{len(rows)} boundaries x {len(settings)} settings and 4 restart checks passed')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'keep_snap'
        build(exe)
        check(exe)
