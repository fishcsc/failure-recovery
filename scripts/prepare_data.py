"""复用旧迁移包/目标机已有数据并校验 SHA256；公开仓库不分发实验数据。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024**2), b''):
            h.update(part)
    return h.hexdigest()


def prepare(legacy, copy=False, toolagent=None, loogle=None, *, squality=None, background=None):
    manifest = json.loads((ROOT/'data/manifest.json').read_text())
    paths = dict(squality=squality, background=background, toolagent=toolagent, loogle=loogle)
    for label, item in manifest.items():
        target = ROOT/item['path']
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            explicit = paths.get(label)
            source = explicit or (legacy/item['path'] if legacy is not None else None)
            if label in ('toolagent', 'loogle') and explicit is None and (source is None or not source.is_file()):
                print(f'{label} 尚未准备。可先运行已准备的数据集，或指定 --{label}-trace。')
                continue
            if source is None or not source.is_file():
                raise ValueError(f'Missing {label} input: {source}; set --{label}-trace or --legacy-package')
            if digest(source) != item['sha256']:
                raise ValueError(f'Input checksum differs: {source}')
            if copy:
                shutil.copy2(source, target)
            else:
                target.symlink_to(source.resolve())
        if digest(target) != item['sha256']:
            raise ValueError(f'Input checksum differs: {target}')
        print(f'{label}: OK, {item["rows"]} rows, {target}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-package', type=Path, default=os.getenv('LEGACY_PACKAGE'))
    parser.add_argument('--copy', action='store_true', help='复制数据，避免之后移动旧迁移包导致链接失效')
    parser.add_argument('--squality-trace', type=Path, help='目标机已有的分词 SQuALITY 输入')
    parser.add_argument('--background-trace', type=Path, help='目标机已有的 traceB 输入')
    parser.add_argument('--toolagent-trace', type=Path, help='目标机已有的私有ToolAgent输入路径')
    parser.add_argument('--loogle-trace', type=Path, help='原始文档顺序、已分词的私有LooGLE输入路径')
    args = parser.parse_args()
    paths = {name: path.expanduser().resolve() for name in ('squality', 'background', 'toolagent', 'loogle')
             if (path := getattr(args, name + '_trace')) is not None}
    prepare(args.legacy_package.expanduser().resolve() if args.legacy_package else None, args.copy, **paths)
