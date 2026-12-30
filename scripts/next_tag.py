'''
Prints the tag that must be created for the current version of the package, or
nothing if it already exists. It never creates the tag.

    python scripts/next_tag.py
'''

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def read_version(source):
    ''' Value of __version__, without importing the package '''
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == '__version__':
            return ast.literal_eval(node.value)

    raise ValueError('__version__ not found')


def parse_tag(tag):
    ''' v0.7 -> (0, 7, 0); None for tags that are not versions '''
    match = re.fullmatch(r'v(\d+)\.(\d+)(?:\.(\d+))?', tag)
    return tuple(int(number or 0) for number in match.groups()) if match else None


def next_tag(version, tags):
    if not re.fullmatch(r'(0|[1-9]\d*)(\.(0|[1-9]\d*)){2}', version):
        raise ValueError(f'version {version!r} is not in the X.Y.Z format')

    current = parse_tag(f'v{version}')
    published = {parsed: tag for tag in tags if (parsed := parse_tag(tag))}

    if current in published:
        return None

    if published and current < max(published):
        raise ValueError(f'version {version} is lower than the last tag, {published[max(published)]}')

    return f'v{version}'


def main():
    tags = subprocess.run(['git', 'tag', '--list'], cwd=ROOT, check=True, capture_output=True, text=True)

    try:
        version = read_version((ROOT / 'lad' / '__init__.py').read_text())
        tag = next_tag(version, tags.stdout.split())
    except ValueError as error:
        sys.exit(f'Error: {error}')

    if tag:
        print(tag)
    else:
        print(f'Version {version} is already tagged', file=sys.stderr)


if __name__ == '__main__':
    main()
