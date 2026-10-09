#!/usr/bin/env python3
"""Table of plan section 4.6 (three numbers per row) + curve by the number of training layouts.

Inputs: summary.json of eval/evaluate.py (all methods on S3), latency files of train/latency.py,
selection.json of train/lora.py select. Method names:
  owlv2_zero_shot, qwen_base_point, qwen_base_metres, lora_n<N>_s<seed>.
Outputs (never overwritten): tabulka.md (Czech), report_summary.json, curve.png, curve.pdf.

Three numbers: validity of the output (strict; lenient reading shown next to it), response time (median
and p95 of the separate latency run; per-row latency of the prediction run as a fallback, marked), position
error (success <= 10 mm primary with the layout bootstrap 95 % interval, <= 5 / 20 mm, median and p90).
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    _ROOT = pathlib.Path(__file__).resolve().parents[1]
    if sys.path and pathlib.Path(sys.path[0]).resolve() == pathlib.Path(__file__).resolve().parent:
        sys.path[0] = str(_ROOT)
    elif str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

import argparse
import re
import statistics
import sys
from pathlib import Path

from common.util import read_json, utc_now, write_json

LORA_RE = re.compile(r'^lora_n(\d+)_s(\d+)$')
LABELS = {
    'owlv2_zero_shot': ('1', 'Detektor bez učení (OWLv2), střed rámečku → metry'),
    'qwen_base_point': ('2', 'Základní Qwen2.5-VL-3B, bod v obraze'),
    'qwen_base_metres': ('3', 'Základní Qwen2.5-VL-3B, původní zadání v metrech'),
}
COLORS = {'lora': '#2a78d6', 'base': '#eb6834', 'ink': '#0b0b0b', 'ink2': '#52514e', 'grid': '#e4e3df',
          'surface': '#fcfcfb'}


def num(v, d=1):
    return '–' if v is None else f'{v:.{d}f}'.replace('.', ',')


def pct(v):
    return '–' if v is None else num(100 * v, 1) + ' %'


def pct_ci(v, ci):
    s = pct(v)
    return s + (f' [{num(100 * ci[0], 1)}; {num(100 * ci[1], 1)}]' if ci and v is not None else '')


def mm_ci(v, ci):
    s = num(v, 1)
    return s + (f' [{num(ci[0], 1)}; {num(ci[1], 1)}]' if ci and v is not None else '')


def latency_text(lat: dict | None, reading: dict) -> tuple[str, dict]:
    if lat:
        return f'{num(lat["median_s"], 2)} / {num(lat["p95_s"], 2)}', {'source': 'separate run', 'n': lat['n'],
                                                                         'median_s': lat['median_s'],
                                                                         'p95_s': lat['p95_s']}
    if reading.get('latency_median_s') is not None:
        return (f'{num(reading["latency_median_s"], 2)} / {num(reading["latency_p95_s"], 2)} *',
                {'source': 'prediction run (fallback)', 'median_s': reading['latency_median_s'],
                 'p95_s': reading['latency_p95_s']})
    return '–', {'source': None}


def row_numbers(reading: dict) -> dict:
    keys = ('validity_strict', 'validity_lenient', 'valid_in_reading', 'correct_object', 'presence_accuracy',
            'false_accept_rate', 'false_reject_rate', 'success_at_5', 'success_at_10', 'success_at_20',
            'median_error_mm', 'p90_error_mm', 'n_error', 'n_rows', 'n_present', 'n_absent')
    out = {k: reading.get(k) for k in keys}
    out['ci95'] = reading.get('ci95')
    return out


def table_line(section, name, reading_label, r, lat_text):
    ci = r.get('ci95') or {}
    return (f'| {section} | {name} | {reading_label} | {pct(r["valid_in_reading"])} | {lat_text} '
            f'| {pct_ci(r["success_at_10"], ci.get("success_at_10"))} | {pct(r["success_at_5"])} '
            f'| {pct(r["success_at_20"])} | {mm_ci(r["median_error_mm"], ci.get("median_error_mm"))} '
            f'| {num(r["p90_error_mm"], 1)} | {r["n_error"]} | {pct(r["false_accept_rate"])} |')


def mean_sd(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def build(eval_summary: dict, latencies: dict, selection: dict | None) -> tuple[str, dict]:
    methods = eval_summary['methods']
    report = {'created_utc': utc_now(), 'n_rows': eval_summary['n_rows'], 'n_present': eval_summary['n_present'],
              'n_absent': eval_summary['n_absent'], 'n_layouts': eval_summary['n_layouts'],
              'selection': (selection or {}).get('chosen'), 'rows': [], 'lora_by_size': {}, 'curve': {}}
    head = ['# Tabulka oddílu 4.6: tři čísla na řádek', '',
            f'Test S3: {eval_summary["n_rows"]} dotazů ({eval_summary["n_present"]} přítomných, '
            f'{eval_summary["n_absent"]} nepřítomných), {eval_summary["n_layouts"]} rozmístění. '
            'Úspěch = vodorovná chyba ≤ 10 mm u správného předmětu s present: true; jmenovatel = přítomné dotazy; '
            'neplatná nebo chybějící odpověď je neúspěch. Intervaly: 95% bootstrap po rozmístěních (B = 2000, seed 0).',
            'Odezva: samostatný proces, zahřátí, 100 dotazů, medián / 95. percentil v sekundách '
            '(hvězdička = jen z běhu predikcí, samostatné měření chybí).', '']
    if selection and selection.get('chosen'):
        ch = selection['chosen']
        head.append(f'Nastavení LoRA vybrané jednou na S2: {ch["epochs"]} epoch, rychlost učení {ch["lr"]:g} '
                    f'(pravidlo: {selection["rule"]}).')
        head.append('')
    head += ['| Řádek 4.6 | Metoda | Čtení | Platnost výstupu | Odezva medián / p95 [s] | Úspěch ≤ 10 mm [95% CI] '
             '| ≤ 5 mm | ≤ 20 mm | Medián chyby [mm] [95% CI] | P90 chyby [mm] | n s chybou | Falešné přijetí |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    lines = []
    for method in ('owlv2_zero_shot', 'qwen_base_point', 'qwen_base_metres'):
        if method not in methods:
            lines.append(f'| {LABELS[method][0]} | {LABELS[method][1]} | – | neměřeno | – | – | – | – | – | – | – | – |')
            report['rows'].append({'method': method, 'status': 'missing'})
            continue
        info = methods[method]
        lat_text, lat_rec = latency_text(latencies.get(method), info['strict'])
        readings = ('strict', 'lenient') if method == 'qwen_base_metres' else ('strict',)
        for reading in readings:
            r = row_numbers(info[reading])
            label = 'striktní' if reading == 'strict' else 'shovívavé'
            lines.append(table_line(LABELS[method][0], LABELS[method][1], label, r, lat_text))
            report['rows'].append({'method': method, 'reading': reading, 'kind': info['kind'], **r, 'latency': lat_rec})
    lora = {}
    for method, info in methods.items():
        m = LORA_RE.match(method)
        if m:
            lora.setdefault(int(m.group(1)), []).append((int(m.group(2)), method, info))
    for n in sorted(lora):
        per_seed = []
        for seed, method, info in sorted(lora[n]):
            lat_text, lat_rec = latency_text(latencies.get(method), info['strict'])
            r = row_numbers(info['strict'])
            lines.append(table_line('4', f'LoRA, bod v obraze, {n} rozmístění S1, seed {seed}', 'striktní', r, lat_text))
            report['rows'].append({'method': method, 'reading': 'strict', 'layouts': n, 'seed': seed, **r,
                                   'latency': lat_rec})
            per_seed.append({'seed': seed, **r, 'latency_median_s': lat_rec.get('median_s'),
                             'latency_p95_s': lat_rec.get('p95_s')})
        agg = {}
        for key in ('valid_in_reading', 'success_at_5', 'success_at_10', 'success_at_20', 'median_error_mm',
                    'p90_error_mm', 'latency_median_s', 'latency_p95_s'):
            agg[key] = mean_sd([p[key] for p in per_seed])
        report['lora_by_size'][n] = {'seeds': per_seed, 'mean_sd': agg}

        def ms(key, scale=1.0, d=1, unit=''):
            m_, s_ = agg[key]
            return '–' if m_ is None else f'{num(scale * m_, d)} ± {num(scale * s_, d)}{unit}'
        lines.append(f'| 4 | **LoRA, {n} rozmístění: průměr ± sm. odch. ({len(per_seed)} seedy)** | striktní '
                     f'| {ms("valid_in_reading", 100, 1, " %")} | {ms("latency_median_s", 1, 2)} / '
                     f'{ms("latency_p95_s", 1, 2)} | {ms("success_at_10", 100, 1, " %")} | {ms("success_at_5", 100, 1, " %")} '
                     f'| {ms("success_at_20", 100, 1, " %")} | {ms("median_error_mm")} | {ms("p90_error_mm")} | – | – |')
    base = methods.get('qwen_base_point', {}).get('strict')
    report['curve'] = {
        'x_layouts': [0] + sorted(lora),
        'base_point': {'success_at_10': base.get('success_at_10') if base else None,
                       'median_error_mm': base.get('median_error_mm') if base else None},
        'lora': {n: {'success_at_10_seeds': [p['success_at_10'] for p in report['lora_by_size'][n]['seeds']],
                     'median_error_mm_seeds': [p['median_error_mm'] for p in report['lora_by_size'][n]['seeds']]}
                 for n in sorted(lora)}}
    text = '\n'.join(head + lines) + '\n'
    return text, report


def plot_curve(report: dict, out_png: Path, out_pdf: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = report['curve']
    sizes = sorted(int(k) for k in c['lora'])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharex=True)
    fig.patch.set_facecolor(COLORS['surface'])
    panels = [('success_at_10', 100.0, 'Úspěch ≤ 10 mm [%]'), ('median_error_mm', 1.0, 'Medián chyby polohy [mm]')]
    from matplotlib.ticker import FuncFormatter
    comma = FuncFormatter(lambda v, _pos: f'{v:g}'.replace('.', ','))
    for ax, (key, scale, title) in zip(axes, panels):
        ax.set_facecolor(COLORS['surface'])
        ax.yaxis.set_major_formatter(comma)
        missing = []
        base_v = c['base_point'][key]
        if base_v is not None:
            ax.plot([0], [scale * base_v], 'o', ms=8, color=COLORS['base'], mec=COLORS['surface'], mew=2,
                    label='základní model (0 rozmístění)', zorder=3)
        else:
            missing.append('0')
        means = []
        for n in sizes:
            vals = [v for v in c['lora'][n][key + '_seeds'] if v is not None]
            if len(vals) < len(c['lora'][n][key + '_seeds']):
                missing.append(f'{n} ({len(c["lora"][n][key + "_seeds"]) - len(vals)} seedy)')
            ax.plot([n] * len(vals), [scale * v for v in vals], 'o', ms=4.5, mfc='none', mec=COLORS['lora'],
                    mew=1.2, alpha=0.9, zorder=2, label='LoRA, jednotlivé seedy' if n == sizes[0] else None)
            means.append(scale * statistics.mean(vals) if vals else None)
        xs = [n for n, m in zip(sizes, means) if m is not None]
        ys = [m for m in means if m is not None]
        if xs:
            ax.plot(xs, ys, '-o', lw=2, ms=7, color=COLORS['lora'], mec=COLORS['surface'], mew=2,
                    label='LoRA, průměr seedů', zorder=3)
        if missing:
            ax.text(0.01, 0.02, 'bez platné polohy: ' + ', '.join(missing), transform=ax.transAxes, fontsize=7.5,
                    color=COLORS['ink2'])
        ax.set_title(title, fontsize=10, color=COLORS['ink'], loc='left')
        ax.set_xticks([0] + sizes)
        ax.set_xlabel('rozmístění S1 v tréninku', fontsize=9, color=COLORS['ink2'])
        ax.grid(axis='y', color=COLORS['grid'], lw=0.8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(COLORS['grid'])
        ax.tick_params(colors=COLORS['ink2'], labelsize=8)
        if key == 'success_at_10':
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=8, labelcolor=COLORS['ink2'])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_png, dpi=200, facecolor=COLORS['surface'])
    fig.savefig(out_pdf, facecolor=COLORS['surface'])
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-summary', required=True)
    ap.add_argument('--latency-dir', default=None)
    ap.add_argument('--selection', default=None)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out_dir).resolve()
    names = ('tabulka.md', 'report_summary.json', 'curve.png', 'curve.pdf')
    if any((out / n).exists() for n in names):
        print(f'CHYBA: výstup v {out} už existuje', file=sys.stderr)
        return 2
    latencies = {}
    if args.latency_dir and Path(args.latency_dir).is_dir():
        for p in sorted(Path(args.latency_dir).glob('*.json')):
            rec = read_json(p)
            if 'median_s' in rec:
                latencies[rec['method']] = rec
    selection = read_json(args.selection) if args.selection else None
    text, report = build(read_json(args.eval_summary), latencies, selection)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'tabulka.md').write_text(text, encoding='utf-8')
    report['inputs'] = {'eval_summary': str(Path(args.eval_summary).resolve()), 'latency_dir': args.latency_dir,
                        'selection': args.selection}
    write_json(out / 'report_summary.json', report)
    if report['curve']['lora']:
        plot_curve(report, out / 'curve.png', out / 'curve.pdf')
    print(f'Hotovo -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
