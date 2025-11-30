import matplotlib.pyplot as plt
import pickle

# load lịch sử loss
with open("loss_history.pkl", "rb") as f:
    history = pickle.load(f)

train_losses = history["train"]
val_losses = history["val"]

plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Training vs Validation Loss")
plt.savefig("loss_curve.png")
print("Đã lưu biểu đồ loss vào loss_curve.png")
plt.show()