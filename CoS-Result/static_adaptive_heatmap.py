# import matplotlib.pyplot as plt
# import numpy as np
# import matplotlib

# # 设置字体和样式
# plt.rcParams.update({
#     'font.size': 12,
#     'axes.titlesize': 14,
#     'axes.labelsize': 12,
#     'xtick.labelsize': 11,
#     'ytick.labelsize': 11,
# })

# # 解析数据（根据你提供的表格）
# # 行标签：0.6, 0.5, 0.4, 0.3, 0.2
# # 列标签：10, 20, 30, 40, 50

# # 数据矩阵（5行×5列）
# data = np.array([
#     [0.00514, 0.26657, 0.34474, 0.70511, np.nan],      # 0.6
#     [0.00366, 0.21371, 0.27453, 0.56186, 0.79072],     # 0.5
#     [0.00237, 0.16597, 0.21247, 0.43348, 0.61161],     # 0.4
#     [0.00117, 0.12248, 0.15548, 0.31549, 0.44778],     # 0.3
#     [np.nan, 0.07989, 0.10177, 0.20575, 0.29084]       # 0.2
# ])

# # 行标签（左侧，从上到下）
# row_labels = ['0.6', '0.5', '0.4', '0.3', '0.2']

# # 列标签（顶部，从左到右）
# col_labels = ['10', '20', '30', '40', '50']

# # 创建图形
# fig, ax = plt.subplots(figsize=(8, 6))

# # 创建热力图
# im = ax.imshow(data, cmap='YlOrRd', aspect='auto')

# # 设置刻度
# ax.set_xticks(np.arange(len(col_labels)))
# ax.set_yticks(np.arange(len(row_labels)))
# ax.set_xticklabels(col_labels)
# ax.set_yticklabels(row_labels)

# # 添加标题和标签
# ax.set_xlabel('Model Compression Ratio', fontsize=12, fontweight='bold', labelpad=10)
# ax.set_ylabel('Density Sparsity', fontsize=12, fontweight='bold', labelpad=10)

# # 在每个单元格中添加文本
# for i in range(len(row_labels)):
#     for j in range(len(col_labels)):
#         if not np.isnan(data[i, j]):
#             # 根据数值大小选择文本颜色
#             text_color = 'white' if data[i, j] > 0.35 else 'black'
#             # 格式化数值显示
#             text = f'{data[i, j]:.5f}'
#             ax.text(j, i, text,
#                     ha='center', va='center',
#                     color=text_color, fontsize=10)

# # 添加颜色条
# cbar = ax.figure.colorbar(im, ax=ax, pad=0.02)
# cbar.ax.tick_params(labelsize=10)

# # 调整布局
# plt.tight_layout()

# # 保存和显示
# plt.savefig('heatmap_exact_match.png', dpi=300, bbox_inches='tight')
# plt.show()











import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 设置字体和样式
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
})

# 你的实际5行10列数据（这里用示例数据，请替换为你的数据）
# 示例：假设每行对应一个stratum type，每列对应某种度量
data = np.array([
    # Col1  Col2  Col3  Col4  Col5  Col6  Col7  Col8  Col9  Col10
    [0.12, 0.23, 0.45, 0.67, 0.89, 0.34, 0.56, 0.78, 0.91, 0.25],  # Malicious
    # [0.08, 0.15, 0.32, 0.54, 0.76, 0.29, 0.43, 0.65, 0.87, 0.18],  # Dir_Low
    [0.8194252832902943, 0.08613737818315641, 0.03141312193072443, 0.01846545686087233, 0.011026274519295514, 0.007857469560916333, 
0.00738643098602213, 0.007257965920141894, 0.007257345315958897, 0.00377327343261759], # Dir_Low
    # [0.05, 0.12, 0.28, 0.49, 0.71, 0.24, 0.38, 0.59, 0.82, 0.15],  # Dir_Mid
    [0.7655899639872256, 0.09643113972503453, 0.046580909832166874, 0.02694304772258839, 0.019032694616203483, 0.014449701026024324, 
     0.011380687866639486, 0.008784483930148808, 0.007487797558379198, 0.0033195737355892277]  ,  # Dir_Mid
    # [0.03, 0.09, 0.24, 0.43, 0.65, 0.19, 0.32, 0.52, 0.76, 0.12],  # Dir_High
    [0.3921808829639818, 0.08507160854676711, 0.023770926336430194, 0.0680122564521378, 0.07793224564484533, 0.0770797385781451, 
     0.07542384850140924, 0.07344762863850629, 0.06803681848047011, 0.05904404585730689],  # Dir_High
    # [0.01, 0.06, 0.19, 0.37, 0.58, 0.14, 0.26, 0.45, 0.69, 0.09],  # Shard
    [0.34480591386586057, 0.08152216203274174, 0.07795768114207045, 0.05444288151318348, 0.05446682428994702, 0.06194894202855175, 
0.07178044473707837, 0.08539789902133899, 0.0916200281327627, 0.07605722323646484],  # Shard
])

# 行标签
row_labels = ['Malicious', 'Dir_Low', 'Dir_Mid', 'Dir_High', 'Shard']

# 列标签 - 根据你的实际含义命名
col_labels = ['0', '1', '2', '3', '4','5', '6', '7', '8', '9']

# 或者如果是时间序列或序号
# col_labels = [f'T{i+1}' for i in range(10)]

# 创建图形
fig, ax = plt.subplots(figsize=(8, 6))

# 创建热力图
im = ax.imshow(data, cmap='YlOrRd', aspect='auto')

# 设置刻度
ax.set_xticks(np.arange(len(col_labels)))
ax.set_yticks(np.arange(len(row_labels)))
ax.set_xticklabels(col_labels)
ax.set_yticklabels(row_labels)

# 旋转x轴标签
plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")

# 添加标题和标签
ax.set_xlabel('Stratum', fontsize=12, fontweight='bold', labelpad=10)
ax.set_ylabel('Scenario', fontsize=12, fontweight='bold', labelpad=10)

# 在每个单元格中添加文本
for i in range(len(row_labels)):
    for j in range(len(col_labels)):
        # 根据数值大小选择文本颜色
        text_color = 'white' if data[i, j] > 0.6 else 'black'
        # 格式化数值显示
        text = f'{data[i, j]:.2f}'  # 两位小数
        ax.text(j, i, text,
                ha='center', va='center',
                color=text_color, fontsize=9)

# 添加颜色条
cbar = ax.figure.colorbar(im, ax=ax, pad=0.02)
# cbar.ax.set_ylabel('Value', rotation=270, labelpad=15, fontsize=11)
cbar.ax.tick_params(labelsize=10)

# 添加细网格线
ax.set_xticks(np.arange(len(col_labels) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(len(row_labels) + 1) - 0.5, minor=True)
ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
ax.tick_params(which='minor', bottom=False, left=False)

# 调整边框
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(0.5)

plt.tight_layout()
plt.savefig('static_adaptive_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()