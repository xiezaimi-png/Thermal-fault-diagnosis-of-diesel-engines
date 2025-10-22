import matplotlib.pyplot as plt
import numpy as np

Label1 = ['p5', 'p6', 'p7', 'p8', 'p9', 'p10', 'p11', 'p15', 'p17', 'p21', 'p22', 'p24']
# 模拟参数
parameters = ['P14', 'P05', 'P06', 'P07', 'P11', 'P12', 'P03', 'P04',
              'P02', 'P08', 'P09', 'P01', 'P10', 'P13']

mean_shap_values = np.array([
    [0.009, 0.009, 0.002, 0.004, 0.002, 0.004, 0.004, 0.007, 0.017, 0.004, 0.007],
    [0.039, 0.079, 0.013, 0.031, 0.023, 0.031, 0.038, 0.090, 0.037, 0.014, 0.060],
    [0.007, 0.009, 0.006, 0.009, 0.009, 0.014, 0.005, 0.007, 0.010, 0.019, 0.006],
    [0.020, 0.015, 0.015, 0.018, 0.036, 0.026, 0.009, 0.024, 0.021, 0.033, 0.016],
    [0.015, 0.026, 0.030, 0.049, 0.027, 0.027, 0.024, 0.019, 0.015, 0.016, 0.041],
    [0.011, 0.011, 0.060, 0.025, 0.027, 0.027, 0.023, 0.016, 0.010, 0.016, 0.018],
    [0.015, 0.022, 0.032, 0.033, 0.031, 0.025, 0.025, 0.020, 0.015, 0.016, 0.031],
    [0.021, 0.007, 0.013, 0.017, 0.014, 0.028, 0.010, 0.009, 0.015, 0.039, 0.010],
    [0.006, 0.009, 0.002, 0.003, 0.002, 0.003, 0.003, 0.004, 0.009, 0.003, 0.006],
    [0.006, 0.007, 0.007, 0.009, 0.011, 0.009, 0.037, 0.008, 0.005, 0.008, 0.012],
    [0.013, 0.006, 0.003, 0.023, 0.008, 0.009, 0.007, 0.007, 0.032, 0.009, 0.005],
    [0.038, 0.011, 0.012, 0.028, 0.023, 0.044, 0.013, 0.015, 0.030, 0.047, 0.017],
])
colors = ['#08306b', '#08519c', '#2171b5',  '#4292c6', '#6baed6', '#9ecae1', '#fdd0a2', '#fcae91', '#fb6a4a', '#ef3b2c', '#99000d']

# 绘制
fig, ax = plt.subplots(figsize=(16, 14))

y_pos = np.arange(len(Label1))
left = np.zeros(len(Label1))

for i in range(mean_shap_values.shape[1]):
    ax.barh(y_pos, mean_shap_values[:, i], left=left, color=colors[i], edgecolor='black', label=f'd{i}')
    left += mean_shap_values[:, i]

ax.set_yticks(y_pos, fontsize=30)
ax.set_yticklabels(Label1, fontsize=30)
ax.set_xlabel('Mean SHAP value', fontsize=30)
ax.set_ylabel('Thermal parameters', fontsize=30)
ax.tick_params(axis='y', length=0)  # 设置 y 轴刻度线长度为 0
ax.tick_params(axis='x', direction='in', length=5, width=2, labelsize=30)
ax.legend(title='', bbox_to_anchor=(0.80, 1), loc='upper left', fontsize=30)
plt.rcParams["font.family"] = "Times New Roman"
plt.tight_layout()
plt.plot()
# 保存图像
plt.savefig(fr"C:\Users\dell\Desktop\PIRF-IDS证据理论多源信息融合稿件修改\Figure\SHAP_parameters_bar.png", dpi=300)
plt.show()