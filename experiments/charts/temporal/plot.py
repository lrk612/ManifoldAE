"""Relative change is (K1 - Top1) / K1, independently per dataset."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description='绘制 29 组完整时间序列对照')
parser.add_argument('--input', type=Path, default=root.parent / 'results/timeseries.csv')
args = parser.parse_args()
with args.input.open(encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
if len(rows) != 29:
    parser.error('This figure requires all 29 datasets.')
(root / 'out').mkdir(exist_ok=True)
plt.rcParams.update(
    {
        'font.family': 'Noto Sans CJK JP',
        'axes.unicode_minus': False,
        'font.size': 10,
        'text.color': '#1e3546',
    }
)
fig, axes = plt.subplots(1, 2, figsize=(13.2, 7))
for ax, group in zip(axes, ['剔除', '保留']):
    data = [r for r in rows if r['分组'] == group]
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(19.7, -2.9)
    ax.text(0.1, -2.1, group + f'的 {len(data)} 组', size=14, fontweight='bold')
    for x, label in zip(
        (0.1, 3.95, 5.35, 6.7, 8.10, 9.38), ['数据集', '最大占比', 'K1', 'Top1', '重建降幅', '生成降幅']
    ):
        ax.text(x, -0.9, label, ha='left' if x == 0.1 else 'center', va='center', color='#476076')
    for i, r in enumerate(data):
        if i % 2 == 0:
            ax.add_patch(Rectangle((0, i - 0.475), 9.98, 0.95, color='#f2f5f9', ec='none'))
        name = (
            r['数据集']
            .replace('CAMELSH (12 variables)', 'CAMELSH (12)')
            .replace('SDWPF (10 variables)', 'SDWPF (10)')
        )
        ax.text(0.1, i, name, va='center', size=9.4)
        ax.text(3.95, i, "%.2f%%" % float(r['最大专家占比 (%)']), ha='center', va='center', size=9)
        for x, v in zip([5.35, 6.7], ['K1', 'Top1']):
            value = r[v + ' 当前值 NRMSE']
            ax.text(x, i, '%.4f' % float(value), ha='center', va='center', size=9.3)
        for x, field in zip([8.10, 9.38], ['当前值 NRMSE', '生成 W1']):
            delta = float(r['Top1 相对 K1 降低 (%) ' + field])
            color = '#007867' if delta > 0 else '#bf4e32'
            ax.add_patch(
                Rectangle(
                    (x - 0.60, i - 0.45),
                    1.20,
                    0.9,
                    color=color,
                    alpha=min(0.23, abs(delta) * 0.009),
                    ec='none',
                )
            )
            ax.text(x, i, f'{delta:+.1f}%', ha='center', va='center', color=color, size=9.1)
    ax.axhline(-0.45, color='#9fadb8', lw=0.8)
    ax.axhline(len(data) - 0.43, color='#9fadb8', lw=0.8)
    for x, f in zip((8.10, 9.38), ['当前值 NRMSE', '生成 W1']):
        med = np.median([float(r['Top1 相对 K1 降低 (%) ' + f]) for r in data])
        ax.text(x, len(data) + 0.22, f'{med:+.1f}%', ha='center', va='center', fontweight='bold')
    ax.text(0.1, len(data) + 0.22, '逐数据集中位数', va='center', fontweight='bold')
    if group == '保留':
        for j, line in enumerate(
            [
                'K1 与 Top1 两列为测试集当前值 NRMSE。',
                '生成距离为标准化窗口上的归一化 $W_1$。',
                '降幅 = (K1 误差 − Top1 误差) / K1 误差。',
                '正值表示 Top1 误差更小，负值表示 K1 误差更小。',
                '最大占比按测试时刻的 Top1 路由统计，表中保留两位小数。',
            ]
        ):
            ax.text(0.1, 13.2 + j * 1.02, line, color='#4c6174', size=9.5)
fig.subplots_adjust(left=0.02, right=0.98, wspace=0.065, top=0.99, bottom=0.01)
fig.savefig(root / 'out/timeseries.png', dpi=165, facecolor='white')
