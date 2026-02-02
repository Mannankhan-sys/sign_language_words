import numpy as np

data = np.load("C:\\MyWorks\\projects\\sign_language_words\\my_custom_dataset\\help\\0.npy")

print("Shape:", data.shape)
print("First frame (first 10 values):")
print(data[0][:10])
