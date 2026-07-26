import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


# 设置字体和样式
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
})

data = np.array([
    [0.6122663585900017, 0.029474956406623738, 0.11765205823398026, 0.0666775184943233, 0.047669293913349106, 0.04304382241704293,
 0.03428409268517191, 0.024589473198986737, 0.01571882434372251, 0.008623601716797547],  # Malicious (示例)
    [0.8194252832902943, 0.08613737818315641, 0.03141312193072443, 0.01846545686087233, 0.011026274519295514,
     0.007857469560916333, 0.00738643098602213, 0.007257965920141894, 0.007257345315958897, 0.00377327343261759], # Dir_Low
    [0.7655899639872256, 0.09643113972503453, 0.046580909832166874, 0.02694304772258839, 0.019032694616203483,
     0.014449701026024324, 0.011380687866639486, 0.008784483930148808, 0.007487797558379198, 0.0033195737355892277],  # Dir_Mid
    [0.3921808829639818, 0.08507160854676711, 0.023770926336430194, 0.0680122564521378, 0.07793224564484533,
     0.0770797385781451, 0.07542384850140924, 0.07344762863850629, 0.06803681848047011, 0.05904404585730689],  # Dir_High
    [0.34480591386586057, 0.08152216203274174, 0.07795768114207045, 0.05444288151318348, 0.05446682428994702,
     0.06194894202855175, 0.07178044473707837, 0.08539789902133899, 0.0916200281327627, 0.07605722323646484],  # Shard
])

row_labels = ['Malicious', 'Dir_Low', 'Dir_Mid', 'Dir_High', 'Shard']
col_labels = [str(i) for i in range(10)]  # strata 0..9

# ====== 1) 计算 rank：1=最大，10=最小 ======
# ranks[i,j] = 1 表示该行(场景)中该 stratum 最重要
ranks = (-data).argsort(axis=1).argsort(axis=1) + 1


fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(ranks, aspect='auto', cmap='RdYlBu_r')  # 不手动指定颜色也行

ax.set_xticks(np.arange(len(col_labels)))
ax.set_yticks(np.arange(len(row_labels)))
ax.set_xticklabels(col_labels)
ax.set_yticklabels(row_labels)

# ax.set_xlabel('Stratum (coalition size)')
# ax.set_ylabel('Scenario')
ax.set_xlabel('Stratum', fontsize=12, fontweight='bold', labelpad=10)
ax.set_ylabel('Scenario', fontsize=12, fontweight='bold', labelpad=10)


# ====== 3) 标出每行 Top-3：加星标 + 加框 ======
for i in range(data.shape[0]):
    top3 = np.argsort(data[i])[::-1][:3]
    for j in top3:
        # 星标
        ax.text(j, i, '★', ha='center', va='center', fontsize=25, fontweight='bold', color='orange')

        # # 方框描边（让打印/投影更清晰）
        # rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='white', linewidth=1.5)
        # ax.add_patch(rect)

# ====== 4) 可选：在格子里写 rank 数字（更直观，但会稍密） ======
for i in range(ranks.shape[0]):
    for j in range(ranks.shape[1]):
        ax.text(j, i, str(ranks[i, j]), ha='center', va='center', fontsize=9, fontweight='bold', color='black')

# ====== 5) colorbar：解释 rank 含义 ======
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Rank (1 = most important)')
cbar.ax.invert_yaxis()  # 让 1 在 colorbar 顶部（更符合直觉）

# 网格线（可选）
ax.set_xticks(np.arange(len(col_labels) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(len(row_labels) + 1) - 0.5, minor=True)
ax.grid(which='minor', linestyle='-', linewidth=0.5, alpha=0.4)
ax.tick_params(which='minor', bottom=False, left=False)

plt.tight_layout()
plt.savefig('strata_rank_heatmap_top3.pdf', dpi=300, bbox_inches='tight')
# plt.show()
