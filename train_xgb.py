import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_absolute_error
from xgboost import XGBRegressor
from xgboost import plot_importance
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']#设置中文字体
plt.rcParams['axes.unicode_minus'] = False#修复负号显示

# 读取数据
data = pd.read_csv("train.csv")
print("原始数据量：",data.shape)

# 保留出现频率最高的岗位
top_position = (
    data['position']
    .value_counts()
    .head(50)
    .index
)
data['position'] = data['position'].apply(
    lambda x:x if x in top_position else '其他岗位'
)

# 数据清洗
# 工作经验转数字

data['jobage'] = pd.to_numeric(
    data['jobage'],
    errors = 'coerce'
)

# 工资转数字
data['salary'] = pd.to_numeric(
    data['salary'],
    errors = 'coerce'
)
data = data.dropna()
# 去除异常工资
data = data[
    (data['salary'] >= 1500)
    &(data['salary'] <= 50000)
]
print("清洗后数据量：",data.shape)

# 对工资取对数
data['salary_log'] = np.log1p(
    data['salary']
)
# One-Hot编码
data = pd.get_dummies(
    data,columns = ['position','education','industry','company_type','workplace']
)

# 特征与标签
X = data.drop(
    columns = [
        'salary',
        'salary_log'
    ]
)
y = data['salary_log']
print("特征维度：",X.shape)

# 划分训练集测试集
X_train,X_test,y_train,y_test =train_test_split(X,y,test_size = 0.2,random_state = 42)
#返回四个结果，分别用X_train,X_test,Y_train,Y_test接收，random_state为随机数生成种子

# XGBoost模型

model = XGBRegressor(
    n_estimators = 1000,
    max_depth = 8,
    learning_rate = 0.03,
    subsample = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 5,
    gamma = 0.1,
    random_state = 42
)
model.fit(X_train,y_train)

# 预测
pred = model.predict(X_test)

# 还原工资
y_test_real = np.expm1(y_test)#实际工资

pred_real = np.expm1(pred)#测试的实际工资
plt.figure(figsize=(8,6))

plt.scatter(
    y_test_real,#x轴
    pred_real,#y轴
    alpha = 0.3#透明度
)
plt.xlabel("真实工资")
plt.ylabel("预测工资")
plt.plot(
    [0,50000],
    [0,50000],
    color = 'red'
)
plt.show()

# 评价指标

r2 = r2_score(y_test_real, pred_real)  # 在原始空间计算衡量模型解释了多少数据的变化
mae = mean_absolute_error(y_test_real, pred_real)  #在原始空间计算，衡量预测的平均误差大小

print("\n====================")
print("R² =", round(r2, 4))
print("MAE =", round(mae, 4))
print("====================\n")

# 特征重要性
feature_imp = pd.DataFrame({
    'feature':X.columns,#特征名称
    'importance':model.feature_importances_#特征重要性分数
})
feature_imp = feature_imp.sort_values(
    by = 'importance',#按importance列排序
    ascending = False#降序
)
print("Top20重要特征：")
print(feature_imp.head(20))

# 特征重要性图
plt.figure(figsize = (12,8))
plot_importance(
    model,
    max_num_features = 15
)
plt.show()
residual = y_test_real - pred_real#残差
plt.figure(figsize = (8,5))
plt.hist(#绘制直方图
    residual,
    bins = 50#分成50个柱子
)
plt.title("预测误差分布")
plt.show()