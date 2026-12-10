"""Command-line entry point for Semantic Compiler V2.0."""
import argparse
import json
from pathlib import Path

from .pipeline import SemanticCompileError, compile_contract


def main():
    parser = argparse.ArgumentParser(description='Compile a versioned spatial-facts contract '
                                                 'into the six-field H3 prompt')
    parser.add_argument('--contract', required=True, type=Path,
                        help='SPATIAL_FACTS_JSON from SpatialDirector Render')
    parser.add_argument('--performance', type=Path, default=None,
                        help='optional spatialdirector.h3.performance/1 document')
    parser.add_argument('--out', required=True, type=Path,
                        help='output prefix; writes .h3.txt and .manifest.json')
    args = parser.parse_args()
    performance = args.performance.read_text(encoding='utf-8-sig') if args.performance else ''
    try:
        result = compile_contract(args.contract.read_text(encoding='utf-8-sig'), performance)
    except SemanticCompileError as exc:
        print(f'FAIL: {exc}')
        raise SystemExit(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.h3.txt').write_text(result.prompt, encoding='utf-8')
    args.out.with_suffix('.manifest.json').write_text(
        json.dumps(result.manifest.to_dict(), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print(f'PASS: {result.prompt_sha256}')


if __name__ == '__main__':
    main()
