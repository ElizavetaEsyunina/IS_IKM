import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
warnings.filterwarnings('ignore')

# ============== ПОДГОТОВКА ДАННЫХ ==============

# Загрузка датасета
data_path = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'
df = pd.read_csv(data_path)

print("Первые 5 строк датасета:")
print(df.head())
print("\nИнформация о датасете:")
print(df.info())

# Определяем признаки (X) и правильный ответ (y)
# Целевая переменная - столбец 'Churn'
y = df['Churn']
# Признаки - все остальные столбцы, кроме 'customerID' и 'Churn'
X = df.drop(columns=['customerID', 'Churn'])

print("\nПризнаки (X):")
print(X.columns.tolist())
print(f"\nЦелевая переменная (y):\n{y.value_counts()}")

# Превращаем категориальные признаки в числа
# Найдем все столбцы с типом 'object'
categorical_cols = X.select_dtypes(include=['object']).columns
print(f"\nКатегориальные признаки: {categorical_cols.tolist()}")

# Применяем LabelEncoder к каждому текстовому столбцу
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    # Применяем к столбцу и заменяем текст на числа
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le # сохраняем кодировщик, чтобы потом использовать для новых данных

print("\nДанные после кодирования:")
print(X.head())

# Масштабирование числовых признаков
numeric_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
# Стандартизация: вычитаем среднее и делим на стандартное отклонение
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

print("\nДанные после масштабирования:")
print(X.head())

# Разделение данных на обучающую и тестовую выборки
# 20% данных на финальный тест. Эти данные будут использованы только 1 раз для финальной оценки
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Оставшиеся 80% на обучение и валидацию
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp)

print(f"\nРазмер обучающей выборки: {X_train.shape}")
print(f"Размер валидационной выборки: {X_val.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")

# Сохранение предобработанных данных
X_train.to_csv('data/X_train.csv', index=False)
X_val.to_csv('data/X_val.csv', index=False)
X_test.to_csv('data/X_test.csv', index=False)
y_train.to_csv('data/y_train.csv', index=False)
y_val.to_csv('data/y_val.csv', index=False)
y_test.to_csv('data/y_test.csv', index=False)

print("\nДанные для обучения сохранены в папку 'data'.")

# ============== ОБУЧЕНИЕ И ДИАГНОСТИКА ==============

# Выбор алгоритмов
# Модель 1: Логистическая регрессия
model_lr = LogisticRegression(random_state=42, max_iter=1000)

# Модель 2: Random Forest
model_rf = RandomForestClassifier(random_state=42, n_estimators=100)

models = {
    'Logistic Regression': model_lr,
    'Random Forest': model_rf
}

# Кросс-валидация для получения усредненной оценки
print("\n=== Кросс-валидация ===")
for name, model in models.items():
    # cross_val_score автоматически делит данные на 5 частей и усредняет результат
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"{name}: Средний ROC-AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

# Обучаем модели на всех обучающих данных и проверяем на валидации
print("\n=== Оценка на валидационной выборке ===")
for name, model in models.items():
    # Обучаем модель
    model.fit(X_train, y_train)

    # Делаем предсказания
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]  # вероятности для класса "Yes"

    # Выводим метрики, которые показывают как модель ошибается
    print(f"\n--- {name} ---")
    print("Classification Report:")
    print(classification_report(y_val, y_pred, target_names=['No Churn', 'Churn']))

    # Матрица ошибок
    cm = confusion_matrix(y_val, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    print(f"ROC-AUC: {roc_auc_score(y_val, y_pred_proba):.4f}")

# ============== ФИНАЛЬНЫЙ ОТБОР И СОХРАНЕНИЕ ==============

# 1. Выбираем лучшую модель на основе стабильности и метрики на валидации
best_model = model_lr
best_model_name = "Logistic Regression"

# Проверка на тестовых данных
# Предсказываем
y_test_pred = best_model.predict(X_test)
y_test_proba = best_model.predict_proba(X_test)[:, 1]

# Финальная оценка
test_roc_auc = roc_auc_score(y_test, y_test_proba)
print(f"\n=== ФИНАЛЬНАЯ ОЦЕНКА НА ТЕСТОВЫХ ДАННЫХ ===")
print(f"Лучшая модель: {best_model_name}")
print(f"ROC-AUC на новых данных: {test_roc_auc:.4f}")

# Анализ ошибок на тесте
cm_test = confusion_matrix(y_test, y_test_pred)
print("\nМатрица ошибок на тестовых данных:")
print(cm_test)
# Подсчет какие ошибки чаще
# FP (верхний правый угол) и FN (нижний левый угол)
fp = cm_test[0, 1]
fn = cm_test[1, 0]
print(f"\nЧаще всего модель путает: Ложноположительные (ошибочно предсказала отток): {fp}, Ложноотрицательные (пропустила отток): {fn}")
if fn > fp:
    print("Модель чаще пропускает реальный отток (False Negatives).")
else:
    print("Модель чаще ошибочно предсказывает отток у лояльных клиентов (False Positives).")


# Сохраняем модель
model_artifacts = {
    'model': best_model,
    'scaler': scaler,
    'label_encoders': label_encoders,
    'feature_columns': X_train.columns.tolist()
}

with open('models/best_model.pkl', 'wb') as f:
    pickle.dump(model_artifacts, f)

print("\nМодель и все параметры сохранены в 'models/best_model.pkl'")

# Отчет
print("\n=== ИТОГОВЫЙ ОТЧЁТ ===")
print(f"Лучшая модель --- {best_model_name}.")
print("  - Выше точность (82% vs 80%)")
print("  - Лучше находит уходящих клиентов (Recall 55% vs 48%)")
print(f"  - ROC-AUC = {test_roc_auc:.4f}")
print(f"Чаще всего модель путает: Ложноотрицательные ошибки = {fn}, Ложноположительные = {fp}")