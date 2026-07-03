import os
import logging
import unittest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LogisticReg(nn.Module):
    """Логистическая регрессия для бинарной классификации."""
    
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
    
    def forward(self, x):
        return self.linear(x)


def train_and_eval(X_train, y_train, X_test, y_test, optimizer_cls, lr, batch_size, epochs=50):
    """Обучает модель и возвращает accuracy на тесте.
    """
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    test_ds = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = LogisticReg(X_train.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optimizer_cls(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b.float().view(-1, 1))
            loss.backward()
            optimizer.step()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_b, y_b in test_loader:
            out = model(X_b)
            preds = (torch.sigmoid(out) > 0.5).float().view(-1)
            total += y_b.size(0)
            correct += (preds == y_b.float()).sum().item()
    return correct / total


def load_data():
    """Загружает и нормализует датасет Breast Cancer.
    """
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test

def experiment_learning_rate(X_train, X_test, y_train, y_test):
    """Исследует влияние learning rate на качество модели."""
    logger.info("Эксперимент: learning rate")
    lrs = [0.1, 0.01, 0.001, 0.0001]
    results = []
    for lr in lrs:
        acc = train_and_eval(X_train, y_train, X_test, y_test,
                             optim.SGD, lr, batch_size=32)
        results.append({'lr': lr, 'accuracy': acc})
        logger.info(f"lr = {lr:<8} -> accuracy = {acc:.4f}")
    
    df = pd.DataFrame(results)
    
    # Визуализация
    plt.figure(figsize=(8, 4))
    plt.plot(df['lr'], df['accuracy'], marker='o')
    plt.xscale('log')
    plt.xlabel('Learning Rate (log scale)')
    plt.ylabel('Accuracy')
    plt.title('Влияние learning rate на accuracy')
    plt.grid(True)
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/exp_learning_rate.png', dpi=100)
    logger.info("График сохранён в plots/exp_learning_rate.png")
    plt.show()
    
    return df


def experiment_batch_size(X_train, X_test, y_train, y_test):
    """Исследует влияние размера батча на качество модели."""
    logger.info("Эксперимент: batch size")
    batch_sizes = [8, 16, 32, 64, 128]
    results = []
    for bs in batch_sizes:
        acc = train_and_eval(X_train, y_train, X_test, y_test,
                             optim.SGD, lr=0.01, batch_size=bs)
        results.append({'batch_size': bs, 'accuracy': acc})
        logger.info(f"batch_size = {bs:<4} -> accuracy = {acc:.4f}")
    
    df = pd.DataFrame(results)
    
    # Визуализация
    plt.figure(figsize=(8, 4))
    plt.plot(df['batch_size'], df['accuracy'], marker='s', color='green')
    plt.xlabel('Batch Size')
    plt.ylabel('Accuracy')
    plt.title('Влияние batch size на accuracy')
    plt.grid(True)
    plt.savefig('plots/exp_batch_size.png', dpi=100)
    logger.info("График сохранён в plots/exp_batch_size.png")
    plt.show()
    
    return df


def experiment_optimizer(X_train, X_test, y_train, y_test):
    """Сравнивает разные оптимизаторы."""
    logger.info("Эксперимент: optimizer")
    optimizers = {
        'SGD': optim.SGD,
        'Adam': optim.Adam,
        'RMSprop': optim.RMSprop
    }
    results = []
    for name, opt_cls in optimizers.items():
        acc = train_and_eval(X_train, y_train, X_test, y_test,
                             opt_cls, lr=0.01, batch_size=32)
        results.append({'optimizer': name, 'accuracy': acc})
        logger.info(f"{name:<8} -> accuracy = {acc:.4f}")
    
    df = pd.DataFrame(results)
    
    # Визуализация
    plt.figure(figsize=(8, 4))
    plt.bar(df['optimizer'], df['accuracy'], color='purple')
    plt.xlabel('Optimizer')
    plt.ylabel('Accuracy')
    plt.title('Сравнение оптимизаторов')
    plt.ylim(0, 1)
    plt.grid(True, axis='y')
    plt.savefig('plots/exp_optimizer.png', dpi=100)
    logger.info("График сохранён в plots/exp_optimizer.png")
    plt.show()
    
    return df

def add_features(X_train, X_test):
    """Создаёт новые признаки для улучшения модели.
    """
    # 1. Полиномиальные признаки (степень 2)
    poly = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    # 2. Взаимодействие первых двух признаков (произведение)
    X_train_inter = np.column_stack([
        X_train_poly,
        (X_train[:, 0] * X_train[:, 1]).reshape(-1, 1)
    ])
    X_test_inter = np.column_stack([
        X_test_poly,
        (X_test[:, 0] * X_test[:, 1]).reshape(-1, 1)
    ])

    # 3. Статистические признаки: среднее и дисперсия по строкам
    X_train_stats = np.column_stack([
        X_train_inter,
        X_train_inter.mean(axis=1).reshape(-1, 1),
        X_train_inter.var(axis=1).reshape(-1, 1)
    ])
    X_test_stats = np.column_stack([
        X_test_inter,
        X_test_inter.mean(axis=1).reshape(-1, 1),
        X_test_inter.var(axis=1).reshape(-1, 1)
    ])

    # Нормализация новых признаков
    scaler = StandardScaler()
    X_train_stats = scaler.fit_transform(X_train_stats)
    X_test_stats = scaler.transform(X_test_stats)

    return X_train_stats, X_test_stats


def experiment_features(X_train, X_test, y_train, y_test):
    """Сравнивает базовую модель и модель с новыми признаками."""
    logger.info("Эксперимент: Feature Engineering")
    
    # Базовая модель
    acc_base = train_and_eval(X_train, y_train, X_test, y_test,
                              optim.Adam, lr=0.01, batch_size=32)
    logger.info(f"Базовая модель: accuracy = {acc_base:.4f}")

    # Модель с новыми признаками
    X_train_new, X_test_new = add_features(X_train, X_test)
    acc_new = train_and_eval(X_train_new, y_train, X_test_new, y_test,
                             optim.Adam, lr=0.01, batch_size=32)
    logger.info(f"С новыми признаками: accuracy = {acc_new:.4f}")
    logger.info(f"Прирост: {acc_new - acc_base:+.4f}")

    df = pd.DataFrame({
        'модель': ['базовая', 'с новыми признаками'],
        'accuracy': [acc_base, acc_new]
    })
    
    # Визуализация
    plt.figure(figsize=(8, 4))
    plt.bar(df['модель'], df['accuracy'], color=['gray', 'orange'])
    plt.xlabel('Модель')
    plt.ylabel('Accuracy')
    plt.title('Сравнение базовой модели и модели с новыми признаками')
    plt.ylim(0, 1)
    plt.grid(True, axis='y')
    plt.savefig('plots/exp_features.png', dpi=100)
    logger.info("График сохранён в plots/exp_features.png")
    plt.show()
    
    return df


class TestExperiments(unittest.TestCase):
    """Тесты для функций экспериментов."""
    
    def setUp(self):
        """Создаёт тестовые данные."""
        self.X_train = np.random.randn(100, 5)
        self.X_test = np.random.randn(20, 5)
        self.y_train = np.random.randint(0, 2, 100)
        self.y_test = np.random.randint(0, 2, 20)
    
    def test_train_and_eval_returns_accuracy(self):
        """Проверяет, что train_and_eval возвращает accuracy в диапазоне [0, 1]."""
        acc = train_and_eval(self.X_train, self.y_train, self.X_test, self.y_test,
                             optim.Adam, lr=0.01, batch_size=16, epochs=5)
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)
    
    def test_add_features_increases_dimensions(self):
        """Проверяет, что add_features увеличивает количество признаков."""
        X_train_new, X_test_new = add_features(self.X_train, self.X_test)
        self.assertGreater(X_train_new.shape[1], self.X_train.shape[1])
        self.assertEqual(X_train_new.shape[0], self.X_train.shape[0])
        self.assertEqual(X_test_new.shape[0], self.X_test.shape[0])


if __name__ == '__main__':
    logger.info("Запуск unit-тестов")
    unittest.main(argv=['first-arg-is-ignored'], exit=False)
    
    # Основная работа
    X_train, X_test, y_train, y_test = load_data()
    
    experiment_learning_rate(X_train, X_test, y_train, y_test)
    experiment_batch_size(X_train, X_test, y_train, y_test)
    experiment_optimizer(X_train, X_test, y_train, y_test)

    experiment_features(X_train, X_test, y_train, y_test)

    logger.info("Задание 3 выполнено")