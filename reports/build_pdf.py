import re, sys, pathlib, markdown
repo = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
md = (repo/'reports/final_report.md').read_text(encoding='utf-8')
figdir = (repo/'results/figures').as_uri()
CAP = {
 '00_class_distribution.png': 'Flows per label (log scale): SQL injection has 87 flows, Benign 13.5 M.',
 '01_flows_per_hour.png': 'Flows per hour as written in the CSV: no traffic at 06–07 h on any day, the trace of a 12-hour clock.',
 '03_k_selection.png': 'Validation macro-F1 against the number of features k; k = 25 is kept.',
 '04_gan_training.png': 'GAN training: losses and distance to real Web flows (best generator at epoch 750).',
 '04_feature_distributions.png': 'Real, GAN and SMOTE Web flows on selected features.',
 '05_validation_comparison.png': 'Validation results of the 9 model × training-set pairs.',
 '06_test_comparison.png': 'Test results of the 9 pairs.',
 '06_roc_pr.png': 'Alert view on test: ROC and precision-recall curves of P(attack).',
 '06_confusion_matrix.png': 'Confusion matrix of LightGBM + GAN on test.',
 '06_shap_importance.png': 'Mean |SHAP| over the test sample.',
 '06_shap_web.png': 'Mean |SHAP| of the Web output on Web flows.',
}
WIDTH = {'00_class_distribution.png': 72, '03_k_selection.png': 55, '06_roc_pr.png': 85, '06_shap_web.png': 62, '04_gan_training.png': 90}
SKIP = set(sys.argv[3].split(',')) if len(sys.argv) > 3 and sys.argv[3] else set()
n = [0]
def fig(m):
    files = [f for f in re.findall(r'`([\w.]+\.png)`', m.group(0)) if f not in SKIP]
    if not files: return ''
    cells = []
    for f in files:
        n[0] += 1
        cells.append(f'\n<div class="figs"><figure style="width:{WIDTH.get(f, 100)}%"><img src="{figdir}/{f}"><figcaption><b>Figure {n[0]}.</b> {CAP[f]}</figcaption></figure></div>\n')
    return ''.join(cells)
md = re.sub(r'\[Figures?: [^\]]*\]', fig, md)
# Python-Markdown needs a blank line before a list (GitHub does not)
L = md.split('\n'); out_l = []
item = re.compile(r'^\s*([-*]|\d+\.) ')
for i, l in enumerate(L):
    if item.match(l) and out_l and out_l[-1].strip() and not item.match(out_l[-1]) and not out_l[-1].startswith(('  ', '|')):
        out_l.append('')
    out_l.append(l)
md = '\n'.join(out_l)
body = markdown.markdown(md, extensions=['tables', 'sane_lists'])
css = '''@page { size: A4; margin: 16mm 17mm 16mm 17mm; }
body { font-family: Calibri, Arial, sans-serif; font-size: 10.5pt; line-height: 1.32; color: #1a1a1a; }
h1 { font-size: 18pt; margin: 0 0 4pt; color: #0F1B2D; }
h2 { font-size: 13.5pt; color: #0F1B2D; border-bottom: 1.2px solid #E4572E; padding-bottom: 2pt; margin: 14pt 0 5pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; color: #3A4A5E; margin: 9pt 0 3pt; page-break-after: avoid; }
p, li { margin: 3pt 0; text-align: justify; } ul, ol { margin: 3pt 0; padding-left: 18pt; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0; font-size: 9pt; page-break-inside: avoid; }
th { background: #0F1B2D; color: #fff; text-align: left; } th, td { border: 0.6px solid #c9d6e3; padding: 2pt 4pt; }
tr:nth-child(even) td { background: #f3f6f9; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #eef2f6; padding: 0 2px; }
pre { background: #eef2f6; padding: 5pt; font-size: 8.5pt; white-space: pre-wrap; }
hr { border: 0; margin: 4pt 0; }
blockquote { margin: 4pt 0; padding: 2pt 8pt; border-left: 3px solid #1B998B; color: #3A4A5E; }
.figs { display: flex; justify-content: center; margin: 6pt 0; page-break-inside: avoid; }
figure { margin: 0; } img { width: 100%; } figcaption { font-size: 8.5pt; color: #3A4A5E; margin-top: 2pt; text-align: left; }
'''
out.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>GAN-Augmented NIDS on CSE-CIC-IDS2018</title><style>{css}</style></head><body>{body}</body></html>', encoding='utf-8')
print('figures', n[0])
