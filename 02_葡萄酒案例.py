# AdaBoost实战葡萄酒数据
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier     # 集成学习
from sklearn.metrics import accuracy_score


df_wine = pd.read_csv("../data/wine0501.csv")
# print(df_wine.head(3))
# df_wine.info()
#分析了数据集  找到特征标签    Alcohol  酒精    色调  Hue
# Class label   葡萄酒种类  3  [1 2 3]    决策树  只识别二分类
# print(df_wine['Class label'].unique())

#数据处理
#过滤标签
df_wine = df_wine[df_wine['Class label']!=3]
print(df_wine['Class label'].unique())   #[1 2]

#获取特征列
x = df_wine[['Alcohol','Hue']]
y=df_wine['Class label']   # 标签列

print(x[:3])
print("*"*24)
print(y[:3])
print(type(y))
# 通过标签编码器 把标签列 转换为数值列   Series[1 2 ]    ndarray[0 1 ]
le = LabelEncoder()
y = le.fit_transform(y)
print(type(y))
# print(y)

#训练集                                        stratify  按比例y品类值
x_train ,x_test ,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=24,stratify=y)


#特征工程  此处暂时省略

#单一决策树
#创建模型对象
es1  = DecisionTreeClassifier(max_depth=3)
#训练模型
es1.fit(x_train,y_train)
#预测
y_pre1 = es1.predict(x_test)
print(f"单一决策树预测结果{y_pre1}")

#模型评估
print(f"单一模型预测正确率{accuracy_score(y_test,y_pre1)}")

# 场景2  -》集成学习   CART树
es2 = AdaBoostClassifier(estimator=es1,n_estimators=100,learning_rate=1.5,algorithm='SAMME')
es2.fit(x_train,y_train)
y_pre2 = es2.predict(x_test)
print(f"AadBoost集成学习预测结果{y_pre2}")
print(f"AadBoost集成学习预测正确率{accuracy_score(y_test,y_pre2)}")