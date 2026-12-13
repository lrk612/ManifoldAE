"""从 temporal/out/<key>/ 下的模型评分汇总结果。缺失的实验不参与统计。"""

import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
CATEGORIES = {'delay': '同质', 'single': '异质', 'cnn': '时空'}


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def comparison(meta, rows):
    single, original = (
        next(r for r in rows if r['seed'] == '1' and r['mode'] == mode) for mode in ('K1', 'orig')
    )
    d = int(original['d'])
    share = float(original['test_share'])
    row = {
        '类别': CATEGORIES[meta['group']],
        '数据集': meta['name'],
        '分组': '保留' if share < 0.9 else '剔除',
        'd': d,
        'K': 2 * d,
        '最大专家占比 (%)': round(100 * share, 7),
        '测试窗数': single['n'],
    }
    for key, field in [('end', '当前值 NRMSE'), ('full', '全窗口 NRMSE'), ('w1', '生成 W1')]:
        ref = float(single[key + '_hard'])
        row['K1 ' + field] = ref
        for mode, title in [('hard', 'Top1'), ('soft', 'Soft'), ('base', 'Phase 1')]:
            row[title + ' ' + field] = float(original[key + '_' + mode])
        for title in ('Top1', 'Soft'):
            delta = 100 * (1 - row[title + ' ' + field] / ref)
            row[title + ' 相对 K1 降低 (%) ' + field] = round(delta, 5)
    return row


def main():
    combined, paired, routed = [], [], []
    for meta in read(HERE / 'datasets.csv'):
        folder = OUT / meta['key']
        if not (folder / 'scores.csv').exists():
            print('No scores', meta['key'])
            continue
        scores = read(folder / 'scores.csv')
        combined.append(comparison(meta, scores))
        if not any(r['mode'] == 'warm' for r in scores):
            continue
        controls = read(folder / 'routing.csv')
        for r in scores:
            m, seed = r['mode'], r['seed']
            ctrl = next((c for c in controls if c['mode'] == m and c['seed'] == seed), {})
            paired.append(
                dict(
                    dataset=r['dataset'],
                    seed=seed,
                    mode=m,
                    train_share=ctrl.get('train_share'),
                    test_share=ctrl.get('test_share'),
                    W1_soft=r['w1_soft'],
                    W1_hard=r['w1_hard'],
                    soft=r['end_soft'],
                    hard=r['end_hard'],
                    fixed=ctrl.get('fixed'),
                    oracle=ctrl.get('oracle'),
                )
            )
        routed.extend(
            {k: v for k, v in c.items() if k != 'mode'} for c in controls if c['mode'] == 'warm'
        )
    write(OUT / 'timeseries.csv', combined)
    write(OUT / 'paired.csv', paired)
    write(OUT / 'route.csv', routed)
    for group in ('保留', '剔除'):
        rows = [r for r in combined if r['分组'] == group]
        if rows:
            print(group, len(rows))
            for key in rows[0]:
                if '相对 K1' in key:
                    print(key, median(r[key] for r in rows))


if __name__ == '__main__':
    main()
