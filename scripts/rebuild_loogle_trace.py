"""Recreate the exact document-order LooGLE trace used by the paper runs."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_data import digest
from workload import qa_request


DATASET = 'bigai-nlco/LooGLE'
REVISION = '4b50b4cb9333b48b3f7ddfd307c1d13369be5d1e'
RAW_CHECKSUMS = {
    'shortdep_qa': '8951521e8c8340a4e6aa5ffcb2e8f058cca154251915acf946e721fcf001e8c7',
    'longdep_qa': '6c047bc6e904e5fd632e44a2f2624d75e85fe0f871c6b74bcfffa918bf2f3624',
}
# Historical source_file values are serialized into the published trace checksum.
PROVENANCE_DIRECTORY = Path(
    '/data2/scchen/tp_error/failure-recovery/data/loogle/hf_cache/'
    f'datasets--bigai-nlco--LooGLE/snapshots/{REVISION}/data')


def source_file(args, name):
    if args.raw_dir:
        return args.raw_dir / f'{name}.jsonl'

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=DATASET, repo_type='dataset', revision=REVISION,
                               filename=f'data/{name}.jsonl', cache_dir=args.output.parent/'hf_cache',
                               local_files_only=not args.download))


def rebuild(args):
    manifest = json.loads((ROOT/'data/manifest.json').read_text())['loogle']
    if args.output.exists():
        if digest(args.output) != manifest['sha256']:
            raise ValueError(f'{args.output} has a different checksum. Choose a new --output.')
        print(f'{args.output}: already matches {manifest["sha256"]}')
        return

    sources = {name: source_file(args, name) for name in RAW_CHECKSUMS}
    for name, path in sources.items():
        if digest(path) != RAW_CHECKSUMS[name]:
            raise ValueError(f'Raw input checksum mismatch: {path}')

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='loogle-rebuild-', dir=args.output.parent) as temporary:
        prepared = Path(temporary)/args.output.name
        count = 0
        with prepared.open('w', encoding='utf-8') as target:
            for name, path in sources.items():
                with path.open(encoding='utf-8') as stream:
                    for index, line in enumerate(stream):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        tokens = qa_request(row, tokenizer, index)
                        if tokens['input_length'] + tokens['output_length'] > 40960:
                            continue
                        record = dict(row, **tokens, subset=name, source_line=index+1,
                                      source_file=str(PROVENANCE_DIRECTORY/f'{name}.jsonl'),
                                      source_sha256=RAW_CHECKSUMS[name])
                        record.pop('timestamp', None)
                        target.write(json.dumps(record, ensure_ascii=False)+'\n')
                        count += 1
        checksum = digest(prepared)
        if count != manifest['rows'] or checksum != manifest['sha256']:
            raise RuntimeError(f'Rebuilt {count} rows with unexpected SHA256 {checksum}')
        prepared.replace(args.output)
    print(f'{args.output}: {count} rows, SHA256 {checksum}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='Existing Qwen3-8B directory')
    parser.add_argument('--raw-dir', type=Path, help='Existing directory containing both raw QA subsets')
    parser.add_argument('--download', action='store_true', help='Allow retrieval of the pinned raw dataset revision')
    parser.add_argument('--output', type=Path, default=ROOT/'data/loogle/loogle_tokens.jsonl')
    rebuild(parser.parse_args())
