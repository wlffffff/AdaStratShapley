import matplotlib.pyplot as plt
import numpy as np


x = [i for i in range(10)]
flip_malicious=	{0: -1.531837,1: 0.119763,2: 0.768082,3: 0.402686,4: 0.304253,5: 0.229485,6: 0.130895,7: 0.070414,8: 0.045447,9: 0.032113}
dirichlet_0001=	{0: 0.383207,
1: -0.083125,
2: 0.023227,
3: 0.066456,
4: 0.076149,
5: 0.075316,
6: 0.073698,
7: 0.071767,
8: 0.066480,
9: 0.057693}
dirichlet_1=	{0: -2.135657,1: 0.112750,2: 0.927635,3: 0.870512,4: 0.694351,5: 0.564190,6: 0.471287,7: 0.402756,8: 0.350611,9: 0.307630}
dirichlet_10=	{0: -2.377173,1: 0.224833,2: 1.106273,3: 0.992976,4: 0.747630,5: 0.572416,6: 0.455168,7: 0.371310,8: 0.308518,9: 0.259817}
shard=	{0: -0.906727,1: 0.328316,2: 0.025147,3: 0.048373,4: 0.093954,5: 0.165446,6: 0.177286,7: 0.188421,8: 0.191644,9: 0.191107}

malicious_list = list(flip_malicious.values())
dirichlet_low_list = list(dirichlet_0001.values())
dirichlet_mid_list = list(dirichlet_1.values())
dirichlet_high_list = list(dirichlet_10.values())
shard_list = list(shard.values())



import matplotlib
plt.style.use('bmh')
# matplotlib.rcParams["figure.facecolor"] = "white"
matplotlib.rcParams["axes.grid"] = False
# plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

# 创建较小的画布（宽度8英寸，高度5英寸）
plt.figure(figsize=(5.2, 4.1))

plt.plot(x, malicious_list, marker='o', label='malicous')
plt.plot(x, dirichlet_low_list, marker='x', label='dirichlet_low')
plt.plot(x, dirichlet_mid_list, marker='*', label='dirichlet_mid')
plt.plot(x, dirichlet_high_list, marker='.', label='dirichlet_high')
plt.plot(x, shard_list, marker='^', label='shard')

# plt.ylim(-1.0, 1.5)
plt.xticks(x)
plt.legend(fontsize = '8')
plt.xlabel('Stratum', fontsize = '13')
plt.ylabel('Marginal contribution', fontsize = '13')
plt.savefig("Experiment_Contribution_of_Stratum.pdf", dpi=600, bbox_inches='tight')
plt.show()

