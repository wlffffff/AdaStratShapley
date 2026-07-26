import matplotlib.pyplot as plt
import numpy as np
import matplotlib

plt.rcParams.update({
    'font.size': 36,           # 控制所有文本的默认大小
    'axes.titlesize': 38,      # 标题字体大小
    'axes.labelsize': 36,      # 坐标轴标签字体大小
    'xtick.labelsize': 36,     # x轴刻度标签字体大小
    'ytick.labelsize': 36,     # y轴刻度标签字体大小
    'legend.fontsize': 36,     # 图例字体大小
    'figure.titlesize': 38     # 图形标题字体大小
})

# 数据准备
methods = ['Malicious', 'Dir_Low', 'Dir_Mid', 'Dir_High', 'Shard']

# 假设的综合评分数据（柱状图）
bar_values = [23, 6, 9, 17, 19]  # Delta综合评分
# bar_values = [56, 94, 91, 48, 49]  # IPSS综合评分

# 假设的折线数据（可以是Top-3或Delta-Shapley）
line_values = [80, 94, 91, 56, 62]  # 比如Top-3分数

# 创建图形
fig, ax = plt.subplots(figsize=(10, 6))

# x轴位置
x = np.arange(len(methods))
width = 0.4  # 柱状图宽度

# 绘制柱状图（综合评分）
bars = ax.bar(x, bar_values, width, 
              color=['#3455A4', '#D04C34', '#7D6C9D', '#C7A844', '#F07A32'],
              edgecolor='black', linewidth=1.5, alpha=0.8)

# 绘制折线图（Top-3评分）
line = ax.plot(x, line_values, color='orange', marker='*', 
               linewidth=3, markersize=15,
               markerfacecolor='white', markeredgewidth=4, 
               markeredgecolor='#FBCCBE')

# 添加数据标签
def add_labels(ax, bars, line_values):
    """添加柱状图和折线图的数据标签"""
    # 柱状图标签
    # for i, bar in enumerate(bars):
    #     height = bar.get_height()
    #     ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
    #             f'{height:.1f}', ha='center', va='bottom', 
    #             fontsize=11, fontweight='bold')
    
    # 折线图标签
    for i, value in enumerate(line_values):
        ax.text(x[i], value + 1, f'{value:.0f}', 
                ha='center', va='bottom', fontsize=30, color='orange')

add_labels(ax, bars, line_values)

# 设置图表属性
ax.set_xlabel
ax.set_ylabel('Coverge (%)')
# ax.set_title('Top-3 Stratum Coverge via Delta-Shapley', pad=20)

ax.set_xticks(x)
# ax.set_xticklabels(methods, fontsize=30)
ax.set_ylim(0, 100)

# 添加网格
ax.grid(True, axis='y', linestyle='--', alpha=0.3)
ax.set_axisbelow(True)

# 添加图例
# ax.legend(loc='upper right', fontsize=11, framealpha=0.9)

# 美化边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('5_methods_comparison.png', dpi=300, bbox_inches='tight')
plt.show()