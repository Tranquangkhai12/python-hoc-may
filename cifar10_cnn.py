import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import pandas as pd
import os

def main():
    print("Bắt đầu tải và chuẩn bị dữ liệu CIFAR-10...")
    # Hyperparameters
    batch_size = 64
    max_epochs = 25
    patience = 5 # Số epoch không cải thiện trước khi dừng sớm (Early Stopping) để xác định epoch hội tụ
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Đang sử dụng thiết bị: {device}")

    # Data transformation
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Tải dataset
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    # --- B1: Xây dựng CNN cơ bản ---
    class BaseCNN(nn.Module):
        def __init__(self):
            super(BaseCNN, self).__init__()
            # Input: 3x32x32 -> Conv(32) -> 32x32x32 -> Pool -> 32x16x16
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            # Input: 32x16x16 -> Conv(64) -> 64x16x16 -> Pool -> 64x8x8
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.fc1 = nn.Linear(64 * 8 * 8, 512)
            self.fc2 = nn.Linear(512, 10)
            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(-1, 64 * 8 * 8)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x

    # --- B2: Cải tiến mô hình ---
    class ImprovedCNN(nn.Module):
        def __init__(self, dropout_rate=0.3):
            super(ImprovedCNN, self).__init__()
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(32) # Batch Normalization 1
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(64) # Batch Normalization 2
            
            # Thêm lớp Conv thứ 3 để mô hình sâu hơn một chút (tùy chọn nhưng thường giúp tăng accuracy)
            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(128)
            
            self.fc1 = nn.Linear(128 * 4 * 4, 512)
            self.dropout = nn.Dropout(dropout_rate) # Dropout
            self.fc2 = nn.Linear(512, 10)
            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.pool(self.relu(self.bn1(self.conv1(x))))
            x = self.pool(self.relu(self.bn2(self.conv2(x))))
            x = self.pool(self.relu(self.bn3(self.conv3(x))))
            x = x.view(-1, 128 * 4 * 4)
            x = self.dropout(self.relu(self.fc1(x)))
            x = self.fc2(x)
            return x

    # Hàm huấn luyện và đánh giá
    def train_and_evaluate(model, optimizer, criterion, name):
        print(f"\n--- Đang huấn luyện mô hình: {name} ---")
        model.to(device)
        start_time = time.time()
        
        best_acc = 0.0
        epochs_no_improve = 0
        convergence_epoch = max_epochs
        best_loss = 0.0

        for epoch in range(max_epochs):
            model.train()
            running_loss = 0.0
            for i, data in enumerate(trainloader, 0):
                inputs, labels = data[0].to(device), data[1].to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            
            epoch_loss = running_loss / len(trainloader)
            
            # Validation
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for data in testloader:
                    inputs, labels = data[0].to(device), data[1].to(device)
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            val_acc = 100 * correct / total
            print(f"Epoch {epoch+1:02d} | Loss: {epoch_loss:.4f} | Validation Acc: {val_acc:.2f}%")
            
            if val_acc > best_acc:
                best_acc = val_acc
                best_loss = epoch_loss
                epochs_no_improve = 0
                convergence_epoch = epoch + 1
            else:
                epochs_no_improve += 1
                
            if epochs_no_improve >= patience:
                print(f"Early stopping kích hoạt! Mô hình hội tụ tại epoch {convergence_epoch}")
                break
                
        train_time = time.time() - start_time
        print(f"Thời gian train: {train_time:.2f} giây\n")
        
        return {
            "Cấu hình mô hình": name,
            "Training Loss (tốt nhất)": round(best_loss, 4),
            "Validation Acc (%)": round(best_acc, 2),
            "Thời gian train (s)": round(train_time, 2),
            "Số epoch hội tụ": convergence_epoch
        }

    criterion = nn.CrossEntropyLoss()
    results = []

    # B1: Mô hình cơ bản, Optimizer SGD
    model_b1 = BaseCNN()
    optimizer_b1 = optim.SGD(model_b1.parameters(), lr=0.01)
    res_b1 = train_and_evaluate(model_b1, optimizer_b1, criterion, "B1: CNN Cơ bản (SGD)")
    results.append(res_b1)

    # B2.1: Thêm BN & Dropout(0.25), Optimizer SGD + Momentum
    model_b2_1 = ImprovedCNN(dropout_rate=0.25)
    optimizer_b2_1 = optim.SGD(model_b2_1.parameters(), lr=0.01, momentum=0.9)
    res_b2_1 = train_and_evaluate(model_b2_1, optimizer_b2_1, criterion, "B2: Cải tiến (Dropout 0.25, SGD+Momentum)")
    results.append(res_b2_1)

    # B2.2: Thêm BN & Dropout(0.5), Optimizer Adam
    model_b2_2 = ImprovedCNN(dropout_rate=0.5)
    optimizer_b2_2 = optim.Adam(model_b2_2.parameters(), lr=0.001)
    res_b2_2 = train_and_evaluate(model_b2_2, optimizer_b2_2, criterion, "B2: Cải tiến (Dropout 0.5, Adam)")
    results.append(res_b2_2)

    # B3: Lập bảng so sánh
    print("\n================== KẾT QUẢ SO SÁNH ==================")
    df = pd.DataFrame(results)
    
    # Lưu kết quả trước cho an toàn
    df.to_csv('ket_qua_cifar10.csv', index=False, encoding='utf-8')
    print("\nĐã lưu kết quả vào file 'ket_qua_cifar10.csv'")
    
    # In bảng ra Terminal
    print(df.to_string(index=False))

if __name__ == '__main__':
    main()
