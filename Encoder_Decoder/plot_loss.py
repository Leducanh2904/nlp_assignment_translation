import matplotlib.pyplot as plt
import pickle

# load lịch sử loss
with open("loss_transformer.pkl", "rb") as f:
    history = pickle.load(f)

train_losses = history["train_losses"]
val_losses = history["valid_losses"]

plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Training vs Validation Loss")
plt.savefig("loss_curve_transformer.png")
print("Đã lưu biểu đồ loss vào loss_curve_attn.png")
plt.show()