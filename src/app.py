# Создание прототипа веб-интерфейса с использованием Gradio

import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Загружаем сохранённую модель
with open('models/best_model.pkl', 'rb') as f:
    artifacts = pickle.load(f)

model = artifacts['model']
scaler = artifacts['scaler']
label_encoders = artifacts['label_encoders']
feature_columns = artifacts['feature_columns']

# Функция для предсказания
def predict_churn(gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
                  InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
                  StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
                  MonthlyCharges, TotalCharges):

    # Создаём словарь с данными от пользователя
    input_data = {
        'gender': gender,
        'SeniorCitizen': SeniorCitizen,
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': tenure,
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges
    }

    # Превращаем словарь в DataFrame
    input_df = pd.DataFrame([input_data])

    # Применяем те же преобразования, что и при обучении
    # Кодируем категориальные признаки
    for col, le in label_encoders.items():
        if col in input_df.columns:
            # Если значение встречалось в обучении, кодируем, иначе ставим -1
            if input_df[col].iloc[0] in le.classes_:
                input_df[col] = le.transform(input_df[col])
            else:
                input_df[col] = -1

    # Масштабируем числовые признаки
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    # Убеждаемся, что порядок колонок совпадает с обучением
    input_df = input_df[feature_columns]

    # Делаем предсказание
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]  # вероятность оттока

    # Возвращаем результат
    if prediction == 1 or probability > 0.5:
        return f"Клиент, скорее всего, УЙДЁТ (вероятность оттока: {probability:.2f})"
    else:
        return f"Клиент, скорее всего, ОСТАНЕТСЯ (вероятность оттока: {probability:.2f})"

# Создаём интерфейс Gradio
# Описываем все поля ввода
inputs = [
    gr.Radio(choices=['Female', 'Male'], label="Пол"),
    gr.Radio(choices=[0, 1], label="Пенсионер (1 - да, 0 - нет)"),
    gr.Radio(choices=['Yes', 'No'], label="Наличие партнёра"),
    gr.Radio(choices=['Yes', 'No'], label="Наличие иждивенцев"),
    gr.Number(label="Срок использования (месяцы)", value=1),
    gr.Radio(choices=['Yes', 'No'], label="Телефонная связь"),
    gr.Radio(choices=['Yes', 'No', 'No phone service'], label="Несколько линий"),
    gr.Radio(choices=['DSL', 'Fiber optic', 'No'], label="Интернет-услуги"),
    gr.Radio(choices=['Yes', 'No', 'No internet service'], label="Онлайн-безопасность"),
    gr.Radio(choices=['Yes', 'No', 'No internet service'], label="Онлайн-резервное копирование"),
    gr.Radio(choices=['Yes', 'No', 'No internet service'], label="Защита устройств"),
    gr.Radio(choices=['Yes', 'No', 'No internet service'], label="Техподдержка"),
    gr.Radio(choices=['Yes', 'No', 'No internet service'], label="Стриминг ТВ"),
    gr.Radio(choices=['Yes', 'No', 'No internet service'], label="Стриминг фильмов"),
    gr.Radio(choices=['Month-to-month', 'One year', 'Two year'], label="Тип контракта"),
    gr.Radio(choices=['Yes', 'No'], label="Безналичный расчёт"),
    gr.Radio(choices=['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], label="Способ оплаты"),
    gr.Number(label="Ежемесячная плата", value=50.0),
    gr.Number(label="Общая плата", value=500.0)
]

output = gr.Textbox(label="Результат предсказания")

# Заголовок и описание
title = "Прогнозирование оттока клиентов телеком-компании"
description = "Введите данные о клиенте, чтобы узнать, насколько вероятно, что он покинет компанию."

# Создаём и запускаем приложение
iface = gr.Interface(fn=predict_churn, inputs=inputs, outputs=output, title=title, description=description)
iface.launch(share=False)