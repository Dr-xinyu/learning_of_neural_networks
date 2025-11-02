# 🧠 Mini Project: Implementing a Neural Network from Scratch with NumPy

## 🎯 Learning Objectives
By completing this project, you will:
- Understand and manually implement **core neural network components** (linear layer, convolution, ReLU, pooling, loss, and parameter update) using **NumPy only**.
- Learn how **forward and backward propagation** work inside a neural network.
- Build and train a **complete end-to-end image classification model** entirely from NumPy code.
- Perform **experimental tuning and model design** to improve performance.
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

2. Complete the **Block 2** in the CNN mode in **Part C**:
    - **Task 7:** Complete the forward function in Block 2
    - **Task 8:** Complete the backward function in Block 2


3. **Run training and validation**
   - Use the provided `train_eval()` function.
   - Dataset should follow this structure: The dataset contains **5 image categories**:
   > `bird`, `car`, `cat`, `dog`, and `person`.

   - Each category has its own folder containing related images.
      Your model should classify each input image into one of these 5 classes.

    - The dataset includes two subsets:
      - **train:** Training dataset. Used for model training.
      - **val:** Validation dataset. Used for local validation to check your model’s accuracy.
        *(Note: The validation dataset here is only for local testing. The online judge uses a hidden test set.)*


4. **Goal:** Achieve **higher validation accuracy** than the provided **base model**.

### **Important Reminder**

Training on CPU takes a long time.
Based on tests, training the `SimpleCNN` for **1 epoch** on CPU takes about **10 minutes**.
If you plan to train for multiple epochs, please reserve enough time for the process.

---

### **Part C (25%) — Leaderboard Competition**
After your model works:

- Submit your trained model and settings to the leaderboard (details provided by the TAs).
- The **highest validation accuracy** will receive the top score.
- Include:
  1. Your completed `basic_section2.ipynb`
  2. Saved weights (e.g. `np.savez('weights.npz', K1, K2, W1, b1, W2, b2)`)

### **Competition Submit System**

*(Details will be updated very soon. You can train your model in advance.)*

---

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

---

## 🧮 Grading Rubric

| Criteria | Description | Weight |
|-----------|--------------|--------|
| **Correctness** | Output and gradient calculations are correct | 40% |
| **Code Quality** | Clean, vectorized, readable code | 20% |
| **Training Success** | Model trains properly and beats baseline | 20% |
| **Leaderboard Performance** | Accuracy relative to peers | 20% |

---

## ⚠️ Common Mistakes

- Shape mismatch (especially after pooling or flattening)
- Incorrect gradient computation (`dW = x @ dY.T` ❌ should be `x.T @ dY`)
- Missing normalization in MSE gradient (`/ N`)
- Forgetting to reuse masks for pooling backward
- Bias broadcasting errors in `xW + b`

---

## 🧭 Recommended Workflow
1. Finish and test all 6 tasks in **`basic_section1.ipynb`**.
2. Copy the correct code into **`basic_section2.ipynb`**.
3. Implement missing parts of **Block 2** and **backward()**.
4. Train using `train_eval()` and check validation accuracy.
5. Fine-tune parameters until your model outperforms the baseline.
6. Submit your notebook and model for the leaderboard competition.

---

## 📜 Academic Integrity
- All code must be implemented **by yourself** using **NumPy**.
- Discussion is allowed, but **code sharing is strictly forbidden**.
- Submissions will be checked for similarity and plagiarism.

---

Good luck, and have fun building your very own neural network from scratch! 🚀
