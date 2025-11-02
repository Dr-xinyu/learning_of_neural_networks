# 🧠 Mini Project 02: Implementing a Neural Network from Scratch with NumPy

## 🎯 Learning Objectives
By completing this project, you will:
- Understand and manually implement **core neural network components** (linear layer, convolution, ReLU, pooling, loss, and parameter update) using **NumPy only**.
- Learn how **forward and backward propagation** work inside a neural network.
- Build a **complete end-to-end image classification model** entirely from NumPy code.
- Perform **fine-tuning** to improve model performance.
- Participate in a **leaderboard challenge** to achieve the highest accuracy.

---

## 🧩 Project Structure and Tasks

### **Part A (60%) — Core Implementation: `basic_section1.ipynb`**
In this notebook, you will complete **6 key functions**, each marked with a placeholder:

```python
# Write your code here
```

Each task corresponds to one neural network component.

#### **Task 1: Linear Layer (Forward)**
- **Function:** `linear_layer(x, W, theta)`
- **Input/Output:**
  - `x`: shape `(N, d_in)`
  - `W`: shape `(d_in, d_out)`
  - `theta`: bias, shape `(d_out,)`
  - **Return:** `y = xW + θ`
- **Goal:** Implement matrix multiplication and bias addition using NumPy (no loops).

#### **Task 2: 2D Convolution (Single Channel)**
- **Function:** `conv2d(X, kernel)`
- **Input/Output:**
  - `X`: shape `(H, W)`
  - `kernel`: shape `(k, k)`
  - **Return:** `(H-k+1, W-k+1)`
- **Goal:** Implement valid convolution manually (no padding, stride=1).

#### **Task 3: ReLU Activation**
- **Function:** `ReLU(X)`
- **Goal:** Return `np.maximum(0, X)` while preserving shape and dtype.

#### **Task 4: Max Pooling**
- **Function:** `max_pool2d(X, k=2)`
- **Goal:** For every non-overlapping 2×2 block, return its maximum value.
  - Input `(H, W)` → Output `(H//2, W//2)`.

#### **Task 5: Mean Squared Error (MSE) Loss and Gradient**
- **Function:** `mse_loss(y_pred, y_true)`
- **Return:**
  - `loss = np.mean((y_pred - y_true)**2)`
  - `dY = 2 * (y_pred - y_true) / N`
- **Goal:** Compute both loss and gradient with respect to `y_pred`.

#### **Task 6: Parameter Update (Gradient Descent)**
- **Function:** `update_params(W, theta, dW, dTheta, lr)`
- **Goal:** Update weights and biases:
  ```python
  W = W - lr * dW
  theta = theta - lr * dTheta
  ```
- Can be in-place or return new arrays.

📌 Each task includes expected outputs and mini-tests inside the notebook — use them to verify your results.

---

### **Part B (20%) — End-to-End Model Training: `basic_section2.ipynb`**
Once you finish Part A:

1. **Copy your implementations** from Part A into the corresponding task sections (`# ===== Task X =====`) in `basic_section2.ipynb`.

2. **Run training and validation**
   - Use the provided `train_eval()` function.
   - Dataset should follow this structure:
     ```
     dataset/
       train/
         class_0/
         class_1/
         ...
       val/
         class_0/
         class_1/
         ...
     ```
   - Images are loaded as grayscale and resized to 32×32 by default.

5. **Goal:** Achieve **higher validation accuracy** than the provided **base model**.

## 🧠 Fine-Tuning Tips

| Parameter | Typical Range | Notes |
|------------|----------------|-------|
| Learning rate (`lr`) | 1e-2 → 1e-3 | Too high → unstable; too low → slow learning |
| Batch size | 16–64 | Smaller batch adds noise → regularization |
| Filter numbers (`f1`, `f2`) | 4–16 | More filters capture richer features |
| Kernel size (`k1`, `k2`) | 3–5 | Larger kernels smooth out details |
| Epochs | 10–30 | Stop when validation accuracy stops improving |
| Data augmentation | ON | Helps generalization |

---

### **Part C (25%) — Leaderboard Competition**
After your model works:

- Submit your trained model and settings to the leaderboard (details provided by the TAs).
- The **highest validation accuracy** will receive the top score.
- Include:
  1. Your completed `basic_section2.ipynb`
  2. Hyperparameters (random seed, learning rate, batch size, epochs)
  3. Optional saved weights (e.g. `np.savez('weights.npz', K1, K2, W1, b1, W2, b2)`)

---

## 🧰 Environment Setup
- Python ≥ 3.8  
- Required libraries: `numpy`, `Pillow`, `tqdm`, `matplotlib` (optional)  
- ❌ Do **not** use PyTorch, TensorFlow, or JAX.  
- ✅ Use **NumPy only** for forward and backward propagation.

---

## 🧾 Deliverables

| File | Description | Weight |
|------|--------------|---------|
| `basic_section1.ipynb` | 6 implemented tasks passing all tests | 60% |
| `basic_section2.ipynb` | Full CNN training and better-than-base accuracy | 20% |
| Leaderboard submission | Highest performance among students | 25% |


## 🧭 Recommended Workflow
1. Finish and test all 6 tasks in **`basic_section1.ipynb`**.  
2. Copy the correct code into **`basic_section2.ipynb`**.  
3. Implement missing parts of **Block 2** and **backward()**.  
4. Train using `train_eval()` and check validation accuracy.  
5. Fine-tune parameters until your model outperforms the baseline.  
6. Submit your notebook and model for the leaderboard competition.

---

Good luck, and have fun building your very own neural network from scratch! 🚀
