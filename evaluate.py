import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = "parking_model.h5"
TEST_DIR = "classification_dataset/test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

model = load_model(MODEL_PATH)

test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

loss, accuracy = model.evaluate(test_gen)

print("\n==============================")
print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy*100:.2f}%")
print("==============================\n")

y_true = test_gen.classes

y_pred_prob = model.predict(test_gen)
y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)

classes = list(test_gen.class_indices.keys())

print("Class Indices:")
print(test_gen.class_indices)

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=classes
))

cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title(
    f"Confusion Matrix\nAccuracy: {accuracy*100:.2f}%",
    fontsize=16,
    fontweight="bold",
    pad=18
)

plt.xlabel("Predicted Label", fontsize=12, fontweight="bold")
plt.ylabel("Actual Label", fontsize=12, fontweight="bold")

plt.xticks(np.arange(len(classes)), classes, fontsize=11)
plt.yticks(np.arange(len(classes)), classes, fontsize=11)

cbar = plt.colorbar()
cbar.set_label("Jumlah Data", rotation=270, labelpad=18)

threshold = cm.max() / 2

for i in range(len(classes)):
    for j in range(len(classes)):
        color = "white" if cm[i, j] > threshold else "black"
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color=color,
            fontsize=18,
            fontweight="bold"
        )

plt.grid(False)
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nConfusion matrix berhasil disimpan sebagai: confusion_matrix.png")