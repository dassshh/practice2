import os
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

from utils import RegressionDataset, ClassificationDataset

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LinearRegressionReg(nn.Module):
    """Линейная регрессия с L1 и L2 регуляризацией."""
    
    def __init__(self, in_features, l1=0.0, l2=0.0):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)
        self.l1 = l1
        self.l2 = l2

    def forward(self, x):
        return self.linear(x)

    def my_loss(self, pred, target):
        """Вычисляет MSE + L1 + L2 регуляризацию."""
        mse = nn.functional.mse_loss(pred, target)
        l1_pen = self.l1 * torch.sum(torch.abs(self.linear.weight))
        l2_pen = self.l2 * torch.sum(self.linear.weight ** 2)
        return mse + l1_pen + l2_pen


class EarlyStopping:
    """Early Stopping для остановки обучения при ухудшении валидационной ошибки."""
    
    def __init__(self, patience=10):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.stop = False
        self.best_weights = None

    def check(self, val_loss, model):
        """Проверяет, нужно ли остановить обучение."""
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        elif val_loss < self.best_loss - 1e-4:
            self.best_loss = val_loss
            self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

    def restore(self, model):
        """Восстанавливает лучшие веса в модель."""
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


def task1_linear():
    logger.info("Начало обучения линейной регрессии")
    
    data = load_diabetes()
    X = data.data
    y = data.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    dataset = RegressionDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = LinearRegressionReg(in_features=X.shape[1], l1=0.01, l2=0.01)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    es = EarlyStopping(patience=15)

    epochs = 300
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = model.my_loss(pred, by)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        train_loss = loss_sum / len(train_loader)

        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            for bx, by in val_loader:
                pred = model(bx)
                val_loss_sum += nn.functional.mse_loss(pred, by).item()
        val_loss = val_loss_sum / len(val_loader)

        if epoch % 20 == 0:
            logger.info(f"Epoch {epoch}: train = {train_loss:.4f}, val = {val_loss:.4f}")

        es.check(val_loss, model)
        if es.stop:
            logger.info(f"Early stopping на эпохе {epoch}")
            break

    es.restore(model)
    logger.info(f"Лучший val_loss: {es.best_loss:.4f}")
    
    # Сохранение модели
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/linreg_reg.pth')
    logger.info("Модель сохранена в models/linreg_reg.pth")


class LogisticRegressionMC(nn.Module):
    """Многоклассовая логистическая регрессия."""
    
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.linear(x)


def task2_logistic():
    logger.info("Начало обучения многоклассовой логистической регрессии")
    
    data = load_iris()
    X = data.data
    y = data.target
    class_names = data.target_names

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_ds = ClassificationDataset(X_train, y_train)
    test_ds = ClassificationDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    num_classes = len(class_names)

    model = LogisticRegressionMC(in_features=X_train.shape[1], num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    epochs = 200
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0
        correct = 0
        total = 0

        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(logits, 1)
            total += by.size(0)
            correct += (preds == by).sum().item()

        if epoch % 40 == 0:
            logger.info(f"Epoch {epoch}: loss = {running_loss / len(train_loader):.4f}, acc = {correct / total:.4f}")

    # Метрики на тесте
    model.eval()
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for bx, by in test_loader:
            logits = model(bx)
            probs = torch.softmax(logits, dim=1)
            _, preds = torch.max(logits, 1)
            all_preds.extend(preds.numpy())
            all_probs.extend(probs.numpy())

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    y_test_np = y_test.numpy()

    precision = precision_score(y_test_np, all_preds, average='macro')
    recall = recall_score(y_test_np, all_preds, average='macro')
    f1 = f1_score(y_test_np, all_preds, average='macro')
    roc_auc = roc_auc_score(y_test_np, all_probs, multi_class='ovr', average='macro')

    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"F1: {f1:.4f}")
    logger.info(f"ROC-AUC: {roc_auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test_np, all_preds)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('predicted')
    plt.ylabel('true')
    plt.title('Confusion matrix')
    plt.tight_layout()
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/confusion_matrix.png', dpi=100)
    logger.info("Confusion matrix сохранена в plots/confusion_matrix.png")
    plt.show()
    
    # Сохранение модели
    torch.save(model.state_dict(), 'models/logreg_mc.pth')
    logger.info("Модель сохранена в models/logreg_mc.pth")


if __name__ == '__main__':
    task1_linear()
    task2_logistic()
    logger.info("Задание 1 выполнено")