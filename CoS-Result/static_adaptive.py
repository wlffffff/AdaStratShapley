# import matplotlib.pyplot as plt
# import numpy as np
# import matplotlib

# plt.rcParams.update({
#     'font.size': 36,           # 控制所有文本的默认大小
#     'axes.titlesize': 38,      # 标题字体大小
#     'axes.labelsize': 36,      # 坐标轴标签字体大小
#     'xtick.labelsize': 36,     # x轴刻度标签字体大小
#     'ytick.labelsize': 36,     # y轴刻度标签字体大小
#     'legend.fontsize': 36,     # 图例字体大小
#     'figure.titlesize': 38     # 图形标题字体大小
# })

# # 数据准备
# methods = ['Malicious', 'Dir_Low', 'Dir_Mid', 'Dir_High', 'Shard']

# # 假设的综合评分数据（柱状图）
# # bar_values = [41, 25, 37, 38, 7]  # Delta综合评分
# bar_values = [66, 42, 47, 50, 54]  # IPSS综合评分

# # 假设的折线数据（可以是Top-3或Delta-Shapley）
# line_values = [74, 47, 58, 60, 61]  # 比如Top-3分数

# # 创建图形
# fig, ax = plt.subplots(figsize=(10, 6))

# # x轴位置
# x = np.arange(len(methods))
# width = 0.4  # 柱状图宽度

# # 绘制柱状图（综合评分）
# bars = ax.bar(x, bar_values, width, 
#               color=['#3455A4', '#D04C34', '#7D6C9D', '#C7A844', '#F07A32'],
#               edgecolor='black', linewidth=1.5, alpha=0.8)

# # 绘制折线图（Top-3评分）
# line = ax.plot(x, line_values, color='orange', marker='*', 
#                linewidth=3, markersize=15,
#                markerfacecolor='white', markeredgewidth=4, 
#                markeredgecolor='#FBCCBE')

# # 添加数据标签
# def add_labels(ax, bars, line_values):
#     """添加柱状图和折线图的数据标签"""
#     # 柱状图标签
#     # for i, bar in enumerate(bars):
#     #     height = bar.get_height()
#     #     ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
#     #             f'{height:.1f}', ha='center', va='bottom', 
#     #             fontsize=11, fontweight='bold')
    
#     # 折线图标签
#     for i, value in enumerate(line_values):
#         ax.text(x[i], value + 1, f'{value:.0f}', 
#                 ha='center', va='bottom', fontsize=30, color='orange')

# add_labels(ax, bars, line_values)

# # 设置图表属性
# ax.set_xlabel
# ax.set_ylabel('Coverge (%)')
# ax.set_title('Top-3 Stratum Coverge', pad=20)

# ax.set_xticks(x)
# ax.set_xticklabels(methods, fontsize=30)
# ax.set_ylim(0, 85)

# # 添加网格
# ax.grid(True, axis='y', linestyle='--', alpha=0.3)
# ax.set_axisbelow(True)

# # 添加图例
# # ax.legend(loc='upper right', fontsize=11, framealpha=0.9)

# # 美化边框
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# # 横坐标倾斜
# plt.xticks(rotation=-45, ha='left')  # ha='right' 使标签对齐更美观
# plt.tight_layout()  # 自动调整布局，防止标签被截断

# plt.tight_layout()
# plt.savefig('static_adaptive.png', dpi=300, bbox_inches='tight')
# plt.show()




























import matplotlib.pyplot as plt
import numpy as np
import matplotlib
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

plt.rcParams.update({
    'font.size': 36,
    'axes.titlesize': 38,
    'axes.labelsize': 36,
    'xtick.labelsize': 40,  # 稍微调小以适应更多柱状图
    'ytick.labelsize': 32,
    'legend.fontsize': 32,
    'figure.titlesize': 38
})

# 数据准备
scenario = ['Dir_Low', 'Dir_Mid', 'Dir_High', 'Shard', 'Malicious']

methods = ['Delta-Shapley', 'IPSS', 'AdaStratShapley']

# 三个桶的数据
bar_data = {
    'Delta-Shapley': [6.090, 9.256, 16.972, 18.687, 23.200],
    'IPSS': [93.698, 88.860, 48.102, 49.429, 55.939],
    'AdaStratShapley': [93.698, 90.860, 52.810, 58.314, 75.156]
}

line_data = [93.698, 90.860, 55.519, 62.182, 79.660]

# 创建图形
fig, ax = plt.subplots(figsize=(18, 12))

# 设置分组柱状图
x = np.arange(len(scenario))  # 方法数量
width = 0.25  # 每个柱状图的宽度
positions = []  # 存储每个柱状图的位置

# 颜色方案
color=['#3455A4', '#D04C34', '#7D6C9D', '#C7A844', '#F07A32'],
# bucket_colors = ['#D04C34',  '#C7A844','#3455A4']  # 三个桶的颜色
# line_colors = "#FB9779"  # 折线图颜色

bucket_colors = ['#3455A4',  '#C7A844','#D04C34']  # 三个桶的颜色
line_colors = "#FB9779"  # 折线图颜色

# 绘制分组柱状图
bar_handles = []  # 用于图例
for i, method in enumerate(methods):
    # 计算当前位置
    pos = x + i * width - (len(methods) - 1) * width / 2
    positions.append(pos)
    
    # 绘制柱状图
    bars = ax.bar(pos, bar_data[method], width, 
                  color=bucket_colors[i],
                   linewidth=1.5, alpha=0.8,
                  label=method)
    # bar_handles.append(bars)

    # 为柱状图添加数据标签（可选）
    for j, value in enumerate(bar_data[method]):
        ax.text(pos[j], value + 0.5, f'{value:.0f}', 
                ha='center', va='bottom', fontsize=32, 
                color='black', fontweight='bold')
# 绘制折线图 - 在柱状图上方，只绘制一条
# 计算折线图的位置（在每组柱状图的中间位置）
middle_positions = x  # 使用原始x位置作为折线图的点

# 绘制折线图
line = ax.plot(middle_positions, line_data, color='#7D6C9D', marker='*', 
               linewidth=4, markersize=18,
               markerfacecolor='white', markeredgewidth=4, 
               markeredgecolor='#7D6C9D',
               label='Optimal')

# line = ax.plot(middle_positions, line_data, color='orange', marker='*', 
#                linewidth=4, markersize=18,
#                markerfacecolor='white', markeredgewidth=4, 
#                markeredgecolor='orange',
#                label='Optimal')               

# 添加折线图数据标签
for j, value in enumerate(line_data):
    ax.text(middle_positions[j], value + 4.8, f'{value:.0f}', 
            ha='center', va='bottom', fontsize=35, 
            color=line_colors, fontweight='bold')

# 设置图表属性
ax.set_xlabel('Scenario', fontsize=40,fontweight='bold', labelpad=20)
ax.set_ylabel('Coverage (%)', fontsize=40,fontweight='bold', labelpad=10)
# ax.set_title('Top-3 Stratum Coverage Comparison', pad=20, fontsize=34)

# 设置x轴刻度 - 使用分类名称
ax.set_xticks(x)
# ax.set_xticklabels(scenario, fontsize=30, rotation=-45, ha='left')
ax.set_xticklabels(scenario)
ax.set_ylim(0, 100)

# 添加网格
ax.grid(True, axis='y', linestyle='--', alpha=0.3)
ax.set_axisbelow(True)

# 美化边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 添加图例
# 创建自定义图例句柄
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# legend_handles = []

# # 添加柱状图的图例
# for i, (method, color) in enumerate(zip(methods, bucket_colors)):
#     legend_handles.append(Patch(facecolor=color, alpha=0.8, 
#                                edgecolor='black', label=method))

# # 添加折线图的图例
# legend_handles.append(Line2D([0], [0], color=line_colors, marker='*', 
#                             markersize=18, markerfacecolor='white',
#                             markeredgewidth=4, markeredgecolor='darkgray',
#                             linewidth=4, label='Optimal'))

# # 添加图例到图形
# ax.legend(handles=legend_handles, loc='upper left', 
#           bbox_to_anchor=(1.05, 1), fontsize=28, framealpha=0.9)


legend_handles = []
for i, (method, color) in enumerate(zip(methods, bucket_colors)):
    legend_handles.append(Patch(facecolor=color, alpha=0.8, 
                                label=method))
legend_handles.append(Line2D([0], [0], color='#7D6C9D', marker='*', 
                            markersize=18, markerfacecolor='white',
                            markeredgewidth=4, markeredgecolor='#7D6C9D',
                            linewidth=4, label='Optimal'))

# 方法1：直接放在图形正上方（推荐）
fig.legend(handles=legend_handles, 
           loc='upper center', 
           bbox_to_anchor=(0.5, 1.06),  # 稍微高于图形
           ncol=4,  # 4个图例项一横排
           fontsize=32,
           framealpha=0.9)

plt.tight_layout()
plt.savefig('static_adaptive.png', dpi=300, bbox_inches='tight')
plt.show()