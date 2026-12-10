"""Offline entry point for the hybrid compiler."""
import argparse
import json
from pathlib import Path
import sys
from .assemble import compile_h3
from .ir import CompileError


def main(argv=None):
    parser = argparse.ArgumentParser(description='Offline spatial compiler')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--performance', type=Path)
    parser.add_argument('--spatial-only', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.spatial_only and args.performance:
        parser.error('--spatial-only cannot be combined with --performance')
    if not args.spatial_only and not args.performance:
        parser.error('--performance is required unless --spatial-only is specified')
    try:
        source = args.input.read_text(encoding='utf-8-sig')
        performance = args.performance.read_text(encoding='utf-8-sig') if args.performance else None
        result = compile_h3(source, performance)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        spatial = ('UNVERIFIED PARTIAL SPATIAL PREVIEW\n' if result.status != 'PASS' else '') + result.spatial + '\n'
        args.out.with_suffix('.spatial.txt').write_text(spatial, encoding='utf-8')
        trace = dict(result.fact_trace, status=result.status, diagnostics=result.diagnostics)
        args.out.with_suffix('.trace.json').write_text(json.dumps(trace, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        if result.prompt is not None and result.status == 'PASS':
            args.out.with_suffix('.h3.txt').write_text(result.prompt, encoding='utf-8')
        for diagnostic in result.diagnostics:
            print(diagnostic, file=sys.stderr)
        return 0 if result.status == 'PASS' else 2
    except (CompileError, OSError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
