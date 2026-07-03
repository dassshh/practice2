import os
import logging
import unittest
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import fetch_california_housing, load_breast_cancer
import matplotlib.pyplot as plt

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class CSVDataset(Dataset):
    """Датасет для загрузки и предобработки CSV файлов.
    """
    
    def __init__(self, csv_path, target_col, task='classification'):
        # 1. Загрузка данных из файла
        df = pd.read_csv(csv_path)
        y = df[target_col]
        X = df.drop(columns=[target_col])
        
        # 2. Предобработка: кодирование категорий
        cat_cols = X.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            
        # 3. Предобработка: нормализация числовых признаков
        scaler = StandardScaler()
        X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        
        # Конвертация в тензоры PyTorch
        self.X = torch.tensor(X.values, dtype=torch.float32)
        if task == 'classification':
            self.y = torch.tensor(y.values, dtype=torch.long)
        else:
            self.y = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)
            
    def __len__(self):
        """Возвращает размер датасета."""
        return len(self.y)
    
    def __getitem__(self, idx):
        """Возвращает пару (признаки, целевая переменная)."""
        return self.X[idx], self.y[idx]

class TestCSVDataset(unittest.TestCase):
    """Тесты для класса CSVDataset."""
    
    def setUp(self):
        """Создаёт тестовый CSV файл."""
        os.makedirs('data', exist_ok=True)
        self.test_path = 'data/test.csv'
        df = pd.DataFrame({
            'feature1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'feature2': [10.0, 20.0, 30.0, 40.0, 50.0],
            'target': [0, 1, 0, 1, 0]
        })
        df.to_csv(self.test_path, index=False)
    
    def test_dataset_length(self):
        """Проверяет, что длина датасета корректна."""
        dataset = CSVDataset(self.test_path, target_col='target', task='classification')
        self.assertEqual(len(dataset), 5)
    
    def test_dataset_getitem(self):
        """Проверяет, что __getitem__ возвращает тензоры."""
        dataset = CSVDataset(self.test_path, target_col='target', task='classification')
        X, y = dataset[0]
        self.assertIsInstance(X, torch.Tensor)
        self.assertIsInstance(y, torch.Tensor)
        self.assertEqual(X.shape[0], 2)  # 2 признака
    
    def test_dataset_regression(self):
        """Проверяет режим регрессии."""
        dataset = CSVDataset(self.test_path, target_col='target', task='regression')
        X, y = dataset[0]
        self.assertEqual(y.shape, torch.Size([1]))


class LinearReg(nn.Module):
    """Линейная регрессия."""
    
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
    
    def forward(self, x):
        return self.linear(x)


class LogisticReg(nn.Module):
    """Логистическая регрессия."""
    
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
    
    def forward(self, x):
        return self.linear(x)


def prepare_csv_datasets():
    """Создаёт CSV файлы для регрессии и бинарной классификации."""
    os.makedirs('data', exist_ok=True)
    
    # Регрессия: California Housing
    data = fetch_california_housing()
    df_reg = pd.DataFrame(data.data, columns=data.feature_names)
    df_reg['target'] = data.target
    df_reg.to_csv('data/california_housing.csv', index=False)
    
    # Классификация: Breast Cancer (бинарная)
    data = load_breast_cancer()
    df_cls = pd.DataFrame(data.data, columns=data.feature_names)
    df_cls['target'] = data.target
    df_cls.to_csv('data/breast_cancer.csv', index=False)
    logger.info("CSV датасеты сохранены в папке data/")


def train_linear_on_csv():
    logger.info("Обучение линейной регрессии (регрессия)")
    dataset = CSVDataset('data/california_housing.csv', target_col='target', task='regression')
    
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    
    model = LinearReg(dataset.X.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001)
    
    losses = []
    for epoch in range(50):
        model.train()
        epoch_loss = 0
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")
    
    # Визуализация
    plt.figure(figsize=(8, 4))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Линейная регрессия: обучение')
    plt.grid(True)
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/linear_regression_training.png', dpi=100)
    logger.info("График сохранён в plots/linear_regression_training.png")
    plt.show()


def train_logistic_on_csv():
    logger.info("Обучение логистической регрессии (бинарная классификация)")
    dataset = CSVDataset('data/breast_cancer.csv', target_col='target', task='classification')
    
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    
    model = LogisticReg(dataset.X.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    
    losses = []
    for epoch in range(50):
        model.train()
        epoch_loss = 0
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b.float().view(-1, 1))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")
    
    # Оценка на тесте
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_b, y_b in test_loader:
            out = model(X_b)
            preds = (torch.sigmoid(out) > 0.5).float().view(-1)
            total += y_b.size(0)
            correct += (preds == y_b.float()).sum().item()
    test_acc = correct / total
    logger.info(f"Test accuracy: {test_acc:.4f}")
    
    # Визуализация
    plt.figure(figsize=(8, 4))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('BCE Loss')
    plt.title('Логистическая регрессия: обучение')
    plt.grid(True)
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/logistic_regression_training.png', dpi=100)
    logger.info("График сохранён в plots/logistic_regression_training.png")
    plt.show()


if __name__ == '__main__':
    logger.info("Запуск unit-тестов")
    unittest.main(argv=['first-arg-is-ignored'], exit=False)
    
    # Основная работа
    prepare_csv_datasets()
    train_linear_on_csv()
    train_logistic_on_csv()
    logger.info("Задание 2 выполнено")