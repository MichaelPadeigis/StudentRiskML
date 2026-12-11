"""Build the A2L submission zip for the Group 13 final report.

Usage (from the repo root):
    python make_submission.py            # final build: refuses if TODOs or the draft-notes block remain
    python make_submission.py --draft    # test run: builds anyway and lists what is still open

What it does:
  1. Checks the report: no \\todo{...} may remain, and the draft-notes block
     (\\newif\\ifdraftnotes ... \\fi) must be deleted, not just switched off.
  2. Compiles Final_Report/final_report.pdf with latexmk.
  3. Zips the compiled PDF plus every git-tracked file in Student_Risk_ML/ (code,
     data/data.csv, outputs/) and Final_Report/ (LaTeX sources, figures).
     Using git's file list keeps out .venv/, __pycache__/ and LaTeX build files.
     Untracked files are NOT included, so commit Michael's outputs first.
  4. Leaves out team working files (PLAN.md, HANDOFF_MICHAEL.md, the instructions PDF)
     and the Progress_Report/ folder.

Output: Group13_Final_Submission.zip in the repo root (gitignored).
"""
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / 'Final_Report'
TEX = REPORT_DIR / 'final_report.tex'
PDF = REPORT_DIR / 'final_report.pdf'
ZIP = ROOT / 'Group13_Final_Submission.zip'
INCLUDE_DIRS = ('Student_Risk_ML/', 'Final_Report/')
INCLUDE_FILES = ('README.md',)
EXCLUDE = {
    'Final_Report/PLAN.md',
    'Final_Report/HANDOFF_MICHAEL.md',
    'Final_Report/Final_Report_Instructions.pdf',
}


def run(*cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace')


def check_report():
    """Return a list of problems that block a final submission."""
    text = TEX.read_text(encoding='utf-8')
    problems = []
    if '\\ifdraftnotes' in text or '\\copynote' in text:
        problems.append('draft-notes block (\\newif\\ifdraftnotes ... \\fi) is still in the file; delete it')
    in_body = False
    for number, line in enumerate(text.splitlines(), start=1):
        in_body = in_body or '\\begin{document}' in line
        code = line.split('%', 1)[0] if not line.lstrip().startswith('%') else ''
        if in_body and '\\todo{' in code:
            problems.append(f'TODO on line {number}: {code.strip()[:70]}')
    return problems


def tracked_files():
    listing = run('git', 'ls-files').stdout.splitlines()
    keep = [f for f in listing
            if (f.startswith(INCLUDE_DIRS) or f in INCLUDE_FILES) and f not in EXCLUDE]
    return [f for f in keep if (ROOT / f).is_file()]


def main():
    draft = '--draft' in sys.argv

    problems = check_report()
    status = run('git', 'status', '--porcelain').stdout.strip()
    if status:
        problems.append('uncommitted changes (only committed files go in the zip):\n    '
                        + status.replace('\n', '\n    '))
    if problems:
        print('Open items:')
        for problem in problems:
            print('  -', problem)
        if not draft:
            sys.exit('\nNot building. Fix the items above, or rerun with --draft for a test zip.')
        print('\n--draft: building anyway.\n')

    print('Compiling the report...')
    result = run('latexmk', '-pdf', '-interaction=nonstopmode', 'final_report.tex', cwd=REPORT_DIR)
    log = (REPORT_DIR / 'final_report.log').read_text(encoding='utf-8', errors='ignore')
    if result.returncode != 0 or re.search(r'^!', log, re.MULTILINE):
        sys.exit('LaTeX failed; see Final_Report/final_report.log')
    pages = re.search(r'Output written on .*?\((\d+) pages', log)
    print(f'  final_report.pdf: {pages.group(1) if pages else "?"} pages')
    for warning in sorted(set(re.findall(r'LaTeX Warning: (?:Reference|Citation|Label).*', log))):
        print('  warning:', warning)

    files = tracked_files()
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(PDF, 'final_report.pdf')
        for name in files:
            archive.write(ROOT / name, name)

    size_mb = ZIP.stat().st_size / 1e6
    print(f'\nWrote {ZIP.name}: {len(files) + 1} files, {size_mb:.1f} MB (A2L limit 50 MB)')
    for folder in ('Student_Risk_ML/outputs/', 'Student_Risk_ML/data/'):
        count = sum(f.startswith(folder) for f in files)
        print(f'  {folder}: {count} files')
    if not any(f.startswith('Student_Risk_ML/outputs/experiments/') for f in files):
        print('  NOTE: no outputs/experiments/ files (exp2 tuning results not committed yet)')


if __name__ == '__main__':
    main()
