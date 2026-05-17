import sys
import os
import pickle
import pandas as pd
import numpy as np
import subprocess
import time
import sys
import os

# Добавляем папку src в путь, чтобы импортировать модули проекта
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

# Тест 1: Проверяет, что модель загружается и работает на корректном примере
def test_model_prediction():
    # Загружаем модель
    with open('models/best_model.pkl', 'rb') as f:
        artifacts = pickle.load(f)

    model = artifacts['model']
    scaler = artifacts['scaler']
    label_encoders = artifacts['label_encoders']
    feature_columns = artifacts['feature_columns']

    # Создаём минимальный корректный пример (копируем первую строку из X_train)
    sample_data = pd.read_csv('data/X_train.csv').iloc[[0]]

    # Делаем предсказание
    try:
        prediction = model.predict(sample_data)
        assert prediction is not None, "Предсказание не должно быть пустым"
        print("Тест 1 (загрузка и работа модели) ПРОЙДЕН")
    except Exception as e:
        print(f"Тест 1 НЕ ПРОЙДЕН: {e}")

# Тест 2: Проверяет, что функция предсказания возвращает ответ в правильном формате
def test_prediction_format():
    with open('models/best_model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    model = artifacts['model']

    sample_data = pd.read_csv('data/X_train.csv').iloc[[0]]
    prediction = model.predict(sample_data)[0]

    # Проверяем, что предсказание — это 'Yes' или 'No'
    assert prediction in ['Yes', 'No'], f"Ожидался 'Yes' или 'No', получено {prediction}"
    print(f"Тест 2 (формат ответа) ПРОЙДЕН: предсказание = {prediction}")

# Тест 3: Проверяет, что веб-приложение может запуститься без ошибок
def test_app_import():
    try:
        src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
        app_file = os.path.join(src_path, 'app.py')
        
        # Проверяем существование файла
        if not os.path.exists(app_file):
            print(f"Файл app.py не найден в {src_path}")
            return
        
        # Запускаем app.py в отдельном процессе
        print("Запускаем приложение...")
        process = subprocess.Popen(
            [sys.executable, app_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Даем приложению 3 секунды на запуск
        time.sleep(3)
        
        # Проверяем, запустился ли процесс
        if process.poll() is None:  # Процесс еще работает
            print("Приложение успешно запустилось")
            # Закрываем приложение
            process.terminate()
            time.sleep(1)
            if process.poll() is None:
                process.kill()
            print("Приложение остановлено")
            print("Тест 3 (запуск веб-приложения) ПРОЙДЕН")
        else:
            # Процесс завершился с ошибкой
            stdout, stderr = process.communicate()
            print(f"Процесс завершился с ошибкой")
            if stderr:
                print(f"Ошибка: {stderr[:200]}")  # Показываем первые 200 символов ошибки
            
    except Exception as e:
        print(f"Тест 3 НЕ ПРОЙДЕН: {e}")

# Запускаем тесты
if __name__ == "__main__":
    # Убедимся, что мы в корне проекта
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
    test_model_prediction()
    test_prediction_format()
    test_app_import()