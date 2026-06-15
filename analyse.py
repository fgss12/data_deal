import pandas as pd
# 读取清洗后的数据
data = pd.read_csv("job_clean.csv",header = None)
data.columns = [
    'position','num','company','job_type','jobage','lang','age',
    'sex','education','workplace','worktime',
    'salary','welfare','hr','phone','adress',
    'company_type','industry','require',
    'worktime_day','worktime_week','skill'
]
# 转数字
data['num'] = pd.to_numeric(data['num'],errors = "coerce").fillna(0)
data['salary'] = pd.to_numeric(data['salary'],errors = "coerce").fillna(0)

# 整体情况
company_count = data['company'].nunique()
job_count = len(data)
worker_count = data['num'].sum()

avg_salary = (
    (data['salary'] * data['num']).sum()
    /
    data.loc[data['salary'] > 0,'num'].sum()
)

print("企业数：",company_count)
print("岗位数：",job_count)
print("招聘人数：",worker_count)
print("平均工资：",round(avg_salary,2))

# 最缺人的行业TOP10
industry_top10 = (
    data.groupby("industry")["num"]
    .sum()
    .sort_values(ascending = False)#从大到小排序
    .head(10)
)


print(industry_top10)
# 工作地点统计
# 生成 workplace.csv
workplace_df = (
    data['workplace']
    .astype(str)
    .value_counts()
    .reset_index()
)
workplace_df.columns = ['place','count']

# 去掉“厦门市”
workplace_df['place'] = (
    workplace_df['place']
    .str.replace('厦门市', '', regex=False)
    .str.strip()
)

districts = [
    '思明区',
    '湖里区',
    '集美区',
    '海沧区',
    '同安区',
    '翔安区'
        ]

workplace_df = workplace_df[
    workplace_df['place'].isin(districts)# is in 是否在
]

workplace_df.to_csv("workplace.csv",index = False,header = False)
print(workplace_df)
print("workplace.csv 已生成")

# 生成 welfare.csv

welfare_list = []#创建空列表
for item in data['welfare']:#遍历
    welfare_list.extend(str(item).split('、'))

welfare_df = (pd.Series(welfare_list)
              .value_counts()
              .reset_index()
              )

welfare_df.columns = ['welfare','count']
welfare_df = welfare_df[
    welfare_df['welfare'] != '其它'
]
welfare_df.to_csv(
    "welfare.csv",
    index=False,
    header=False
)
print("welfare.csv已生成")
