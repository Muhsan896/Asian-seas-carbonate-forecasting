"""Run selected source-preserving scripts; no dependency is executed implicitly."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List scripts without running them')
    parser.add_argument('--check-inputs', action='store_true', help='Check configured input file paths only')
    parser.add_argument('--step', action='append', default=[], help='Exact script ID; repeat for multiple scripts')
    parser.add_argument('--profile', choices=['manuscript', 'figures', 'all'])
    parser.add_argument('--dry-run', action='store_true', help='Print selected commands without executing')
    parser.add_argument('--config', help='Path to a JSON configuration')
    args = parser.parse_args()
    if args.config:
        os.environ['CARBONATE_CONFIG'] = args.config
    workflow = json.loads((REPO / 'workflow.json').read_text())
    registry = {entry['id']: entry for entry in workflow}
    if args.list:
        for entry in workflow:
            print(f"{entry['id']:34} {entry['role']:12} dependencies: {', '.join(entry['depends_on']) or 'source inputs'}")
    if args.check_inputs:
        from project_config import DATA_ROOT, STUDY_ROOT, CONFIG, input_file
        print('Data root:', DATA_ROOT)
        print('Study output root:', STUDY_ROOT)
        missing = []
        for key in CONFIG['files']:
            path = input_file(key)
            ok = path.is_file()
            print(f"{'OK' if ok else 'MISSING'} {key}: {path}")
            if not ok:
                missing.append(key)
        if missing:
            return 1
    if args.step and args.profile:
        parser.error('Choose --step or --profile, not both.')
    selected = list(args.step)
    if args.profile:
        if args.profile == 'all':
            selected = [e['id'] for e in workflow]
        elif args.profile == 'manuscript':
            # Full matrix heatmaps are included for the raw-correlation supplement.
            selected = [e['id'] for e in workflow if e['role'] != 'optional' or e['id'] == '11_correlation_heatmaps']
        else:
            selected = [e['id'] for e in workflow if e['role'] == 'figure']
            selected.insert(-1, '12_predictor_distributions')
    if not selected:
        if not args.list and not args.check_inputs:
            parser.print_help()
        return 0
    missing_ids = [key for key in selected if key not in registry]
    if missing_ids:
        parser.error('Unknown script ID(s): ' + ', '.join(missing_ids))
    env = os.environ.copy()
    env.setdefault('MPLBACKEND', 'Agg')
    for key in selected:
        entry = registry[key]
        command = [sys.executable, str(REPO / entry['script'])]
        print('\nRunning' if not args.dry_run else '\nWould run', key, flush=True)
        print('Requires saved outputs from:', ', '.join(entry['depends_on']) or 'configured input files', flush=True)
        if args.dry_run:
            print(subprocess.list2cmdline(command))
        else:
            subprocess.run(command, cwd=REPO, env=env, check=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())
