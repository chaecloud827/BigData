# ==============================================================================
# [빅데이터 분석 기말 프로젝트]
# 주제: 특성 공학(Feature Engineering) 파이프라인 설계 및 머신러닝 알고리즘 성능 비교
# ==============================================================================

# ------------------------------------------------------------------------------
# STEP 0: 라이브러리 및 데이터 로드
# ------------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Scikit-Learn 전처리 및 파이프라인 패키지
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel

# 머신러닝 알고리즘 패키지
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

# 성능 평가 지표 패키지
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. 데이터 로드 (Seaborn에 내장된 타이타닉 데이터 활용)
print("=== 1. 데이터 로드 및 확인 ===")
df = sns.load_dataset('titanic')

# 2. 불필요한/중복 변수 사전 제거
# (survived와 중복되는 alive, 결측치가 너무 많은 deck 등 삭제)
drop_cols = ['deck', 'alive', 'class', 'who', 'adult_male', 'embark_town']
df = df.drop(drop_cols, axis=1)

print(f"데이터 크기 (Shape): {df.shape}")
display(df.head())


# ------------------------------------------------------------------------------
# STEP 1: 탐색적 데이터 분석 (EDA)
# ------------------------------------------------------------------------------
print("\n=== 2. 탐색적 데이터 분석 (EDA) ===")

# 1-1. 결측치 비율 분석
print("\n[결측치 비율 분석 (%)]")
missing_ratio = (df.isnull().sum() / len(df)) * 100
print(missing_ratio[missing_ratio > 0].sort_values(ascending=False))

# 1-2. 타겟 변수 (Survived) 분포 시각화
plt.figure(figsize=(6, 4))
sns.countplot(x='survived', data=df, palette='Set2')
plt.title('Target Variable Distribution (Survived)')
plt.show()

# 1-3. 주요 연속형 변수 분포 및 이상치 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Age 분포
sns.histplot(df['age'].dropna(), bins=30, kde=True, ax=axes[0], color='skyblue')
axes[0].set_title('Age Distribution (Histogram)')
# Fare 이상치
sns.boxplot(y='fare', data=df, ax=axes[1], color='salmon')
axes[1].set_title('Fare Distribution (Boxplot)')
plt.show()

# 1-4. 상관관계 분석 (Heatmap)
plt.figure(figsize=(8, 6))
numeric_cols = df.select_dtypes(include=[np.number]).columns
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Pearson Correlation Heatmap')
plt.show()


# ------------------------------------------------------------------------------
# STEP 2: 특성 공학 - 파생 변수 생성 (과제 필수 요건: 2개 이상)
# ------------------------------------------------------------------------------
print("\n=== 3. 특성 공학 (파생 변수 생성) ===")

# 파생 변수 1: Family_Size (가족 구성원 총합)
df['Family_Size'] = df['sibsp'] + df['parch'] + 1

# 파생 변수 2: Is_Alone (혼자 탑승했는지 여부 이진화)
df['Is_Alone'] = (df['Family_Size'] == 1).astype(int)

# 파생 변수 3: Fare_Per_Person (1인당 요금 산출)
# 요금이 0인 경우를 방지하기 위해 아주 작은 값을 더해줌
df['Fare_Per_Person'] = df['fare'] / df['Family_Size']

print("파생 변수 생성 완료. 현재 컬럼 목록:")
print(df.columns.tolist())


# ------------------------------------------------------------------------------
# STEP 3: 모델링 준비 및 전처리 파이프라인 설계
# ------------------------------------------------------------------------------
print("\n=== 4. 모델 학습 준비 및 파이프라인 세팅 ===")

# 독립 변수(X)와 종속 변수(y) 분리
X = df.drop('survived', axis=1)
y = df['survived']

# Train / Test 분할 (8:2 비율, 클래스 불균형 유지를 위해 stratify 적용)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 변수 타입별로 리스트 분류
num_features = ['age', 'fare', 'sibsp', 'parch', 'Family_Size', 'Fare_Per_Person']
cat_features = ['pclass', 'sex', 'embarked', 'Is_Alone']

# 성능 평가 함수 정의
def evaluate_model(y_true, y_pred, y_prob):
    return {
        'Accuracy': round(accuracy_score(y_true, y_pred), 4),
        'Precision': round(precision_score(y_true, y_pred), 4),
        'Recall': round(recall_score(y_true, y_pred), 4),
        'F1-score': round(f1_score(y_true, y_pred), 4),
        'ROC-AUC': round(roc_auc_score(y_true, y_prob), 4)
    }

results = []

# ------------------------------------------------------------------------------
# STEP 4: 파이프라인 기반 조합별 실험 진행 (과제 필수 조건)
# ------------------------------------------------------------------------------
# 실험 환경 세팅: 딕셔너리 형태로 각 실험의 파라미터를 정의
experiments = {
    'Base': {
        'num_imputer': SimpleImputer(strategy='mean'), 
        'cat_imputer': SimpleImputer(strategy='most_frequent'),
        'scaler': 'passthrough', # 스케일링 안함
        'encoder': OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
        'selector': 'passthrough' # 변수 선택 안함
    },
    'Exp-1': {
        'num_imputer': SimpleImputer(strategy='mean'),
        'cat_imputer': SimpleImputer(strategy='most_frequent'),
        'scaler': StandardScaler(),
        'encoder': OneHotEncoder(handle_unknown='ignore', sparse_output=False),
        'selector': 'passthrough'
    },
    'Exp-2': {
        'num_imputer': SimpleImputer(strategy='median'),
        'cat_imputer': SimpleImputer(strategy='most_frequent'),
        'scaler': MinMaxScaler(),
        'encoder': OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
        'selector': SelectKBest(score_func=f_classif, k=6) # 중요도 상위 6개 선택
    },
    'Exp-3': {
        'num_imputer': SimpleImputer(strategy='most_frequent'),
        'cat_imputer': SimpleImputer(strategy='most_frequent'),
        'scaler': RobustScaler(),
        'encoder': OneHotEncoder(handle_unknown='ignore', sparse_output=False),
        'selector': SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42)) # RF 중요도 기반 선택
    }
}

# 사용할 알고리즘 3종 정의
models = {
    'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
    'RandomForest': RandomForestClassifier(random_state=42),
    'LightGBM': LGBMClassifier(random_state=42, verbose=-1)
}

print("파이프라인 실험 시작 (Base, Exp-1, Exp-2, Exp-3) ...")

# 각 실험 조건별로 순회하며 파이프라인 학습 및 평가
for exp_name, config in experiments.items():
    
    # 1. 수치형 데이터 전처리 파이프라인
    num_transformer = Pipeline(steps=[
        ('imputer', config['num_imputer']),
        ('scaler', config['scaler'])
    ])
    
    # 2. 범주형 데이터 전처리 파이프라인
    cat_transformer = Pipeline(steps=[
        ('imputer', config['cat_imputer']),
        ('encoder', config['encoder'])
    ])
    
    # 3. 컬럼 트랜스포머를 통한 전처리 통합
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_features),
        ('cat', cat_transformer, cat_features)
    ])
    
    # 4. 각 알고리즘별로 전체 파이프라인 결합 및 학습
    for model_name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('selector', config['selector']),
            ('classifier', model)
        ])
        
        # 모델 학습
        pipeline.fit(X_train, y_train)
        
        # 테스트 셋 예측
        y_pred = pipeline.predict(X_test)
        
        # ROC-AUC를 위한 확률값 예측 (로지스틱 회귀와 트리 모델의 함수 처리 방식 차이 고려)
        if hasattr(pipeline.named_steps['classifier'], 'predict_proba'):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred # 확률 예측을 지원하지 않을 경우
            
        # 성능 평가 및 저장
        metrics = evaluate_model(y_test, y_pred, y_prob)
        metrics['Experiment'] = exp_name
        metrics['Model'] = model_name
        results.append(metrics)

# ------------------------------------------------------------------------------
# STEP 5: 최종 실험 결과 출력
# ------------------------------------------------------------------------------
# 결과를 데이터프레임으로 변환하여 출력
results_df = pd.DataFrame(results)
columns_order = ['Experiment', 'Model', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC']
results_df = results_df[columns_order]

print("\n==========================================================")
print(" 5. 특성 공학 실험 조합 및 알고리즘별 성능 비교표 (최종 결과) ")
print("==========================================================")

display(results_df.sort_values(by=['Experiment', 'ROC-AUC'], ascending=[True, False]))

# results_df.to_csv('feature_engineering_results.csv', index=False)
