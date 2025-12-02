import matplotlib.pyplot as plt
import os
from matplotlib.ticker import MaxNLocator

MODEL_LIST = ["AHTR_SaintGall_cDDM", "G-AHTR_SaintGall_cDDM"]
COLOUR_LIST = ["cornflowerblue", "tomato"]

for model_name, colour in zip(MODEL_LIST, COLOUR_LIST):
    model_path = os.path.join("saved_models", model_name)
    # loop over all variants of one model
    for model in os.listdir(model_path):
        csv_path = os.path.join(model_path, model, "log_table.csv")
        with open(csv_path) as f:
            lines = [line.strip() for line in f if line.strip()]
        label = lines[0]  # "seed=1"
        values = [float(x) for x in lines[1:]]
        plt.plot(values, color = colour)
    plt.plot([], [], label = model_name)

plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy of Training")
plt.legend()
plt.show()