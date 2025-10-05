import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

"""
案例：集成学习值bagging思想 随机森林算法 代码
   集成学习：
        概述：把多个弱学习器，组成成一个强的学习器的过程-》集成学习。‘=
        思想：
            bagging思想：
                1：有放回的随机抽取
                2：平权投票
                3：可以并行执行
            boosting思想：
                1：每次训练都使用全部的训练集（样本）
                2：加权投票 ：-》 预测正确 ：权重降低 ，预测错误：权重升高
                3：只能串行执行
            bagging思想代表：
                随机森林算法
            
            随机森林：
                1：每个弱学习器都是CART树（必须二叉树） 
                2：有放回的随机抽样，平权投票，并行执行
"""

# 2、读取数据
data = pd.read_csv("../data/train.csv")
# print(data)

# 3、数据预处理
# 抽取特征和标签
x = data[['Pclass', 'Sex', 'Age']].copy()
y = data['Survived']

# 4、处理控制
x['Age'] = x['Age'].fillna(x['Age'].mean())

x = pd.get_dummies(x)
x.info()

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=24)

#做特征工程（标准化）
#单一决策树
# es = DecisionTreeClassifier()
# es.fit(x_train,y_train)
# y_pre = es.predict(x_test)
# print(f"y预测值 {y_pre}")
# #决策树模型预测准确率
# print(f"决策树模型预测准确率 {es.score(x_test, y_test)}")
# print("*"*24)

#场景2：随机森林算法
es2 = RandomForestClassifier
#训练
es2.fit(x_train,y_train)
#预测
y_pre2 = es2.predict(x_test)
print(es2.__delattr__())
print(es2.get_params())
print(f"随机森林模型预测准确率 {es2.score(x_test, y_test)}")
#
# # #场景3 网格搜索
# es3 = RandomForestClassifier()
# # params = {"n_estimators":[i for i in range(30,300,2)],'max_depth':[i for i in range(2,50,2)]}
# gs_es = GridSearchCV(es3,param_grid=params,cv=8)
# gs_es.fit(x_train,y_train)
# gs_es.best_estimator_
# gs_es.feature_importances_
# y_pre3 = gs_es.predict(x_test)
# print(f"预测值{y_pre3}")
# print(f"随机森林模型预测准确率 {gs_es.score(x_test, y_test)}")
# print(f"最佳参数{gs_es.best_params_}")