import numpy as np
from scipy.stats import spearmanr
import math

def cosine_similarity(dict1, dict2):
    list1 = list(dict1.values())
    list2 = list(dict2.values())
    
    return np.dot(list1, list2) / (np.linalg.norm(list1) * np.linalg.norm(list2))

def max_difference(dict1, dict2):
    list1 = list(dict1.values())
    list2 = list(dict2.values())
    max = 0
    for i in range(len(list1)):
        if abs(list1[i]-list2[i]) > max:
            max = abs(list1[i]-list2[i])
    return max


Exact_Shapley = np.array([7, 1, 6, 2, 8, 4, 9, 0, 3, 5])

TMC_Shapley = np.array([2, 7, 6, 4, 8, 5, 0, 3, 1, 9])

MAB_Shapley = np.array([7, 5, 3, 1, 8, 0, 9, 6, 4, 2])

GTG_Shapley = np.array( [4, 9, 3, 6, 0, 7, 8, 5, 1, 2])

Delta_Shapley = np.array([4, 9, 3, 6, 7, 0, 8, 5, 1, 2])

IPSS_Shapley = np.array([7, 1, 6, 3, 4, 2, 8, 9, 5, 0])

 
# 计算斯皮尔曼等级相关性
# coef, p_value = spearmanr(Exact_Shapley, MAB_Shapley) # 0.5515151515151515
# coef, p_value = spearmanr(Exact_Shapley, GTG_Shapley) # 1
coef, p_value = spearmanr(Exact_Shapley, MAB_Shapley) 

print(f"斯皮尔曼等级相关系数: {coef}")
# print(f"p值: {p_value}")

Exact_Shapley_Value = {0: 2.84009563190833,	1: 2.6108037193497973,	2: 2.7446574868782188,	3: 2.8422093804748285,	4: 2.797970370179605,	5: 2.979650374076197,	6: 2.7048312987481795,	7: 1.893892790672798,	8: 2.7643444459234927,	9: 2.8114444127749842	



}

Delta_Shapley_Value = {0: 12.110800474882126,	1: 22.177200309932232,	2: 40.00939963757992,	3: -5.9705997705459595,	4: -22.98060018569231,	5: 19.795300625264645,	6: -3.468499928712845,	7: 8.80600020289421,	8: 17.312500521540642,	9: -8.35309986770153	




}

TMC_Shapley_Value = {0: 0.5358493385463953,	1: 0.6233560064186653,	2: 0.10660966373980045,	3: 0.6040979951868454,	4: 0.28149399218459925,	5: 0.4661139894028505,	6: 0.2377666554848353,	7: 0.2309623226771752,	8: 0.4199349747598171,	9: 0.6651766480008762	



}

MAB_Shapley_Value = {0: 0.3356395190404284,	1: 0.2973900738985293,	2: 0.46284253311949597,	3: 0.2583900361514044,	4: 0.45549729705034275,	5: 0.25173336831586696,	6: 0.44519070847817355,	7: 0.11853637818010554,	8: 0.3100168214253491,	9: 0.4272116206852453	







                     }  

IPSS_Shapley_Value = {0: 2.4834955656694033,	1: 2.259264436446958,	2: 2.4426655554937,	3: 2.3960200029114875,	4: 2.4390600175493296,	5: 2.452433348115948,	6: 2.3308299856881294,	7: 1.8969522255162399,	8: 2.4455989192757346,	9: 2.447574446350336	}

GTG_Shapley_Value = {0: 0.4683699913322927,	1: 0.7559666596353054,	2: 1.2099566593766213,	3: 0.1532066581149896,	4: -0.2401266855498155,	5: 0.717010001093149,	6: 0.15502664024631183,	7: 0.4737866669893266,	8: 0.6529633566737175,	9: 0.09184998770554861	


}

# 计算余弦相似度
# similarity = cosine_similarity(Exact_Shapley_Value, GTG_Shapley_Value) # 0.9997343798372547
# similarity = cosine_similarity(Exact_Shapley_Value, MAB_Shapley_Value) # 0.9867514726642874   
similarity = cosine_similarity(Exact_Shapley_Value, MAB_Shapley_Value) # 
print(f"cos_distance: {similarity}")

# max_diff = max_difference(Exact_Shapley_Value, GTG_Shapley_Value) # 0.07459421109219178
max_diff = max_difference(Exact_Shapley_Value, MAB_Shapley_Value) # 1.6448773020848861
# max_diff = max_difference(Exact_Shapley_Value, Delta_Shapley_Value) # 
print(f"max_distance: {max_diff}")