# Automatic Differentiation

This repository contains a custom **automatic differentiation framework** implemented from scratch in Python, designed to support the core computations used in machine learning and deep learning models. The framework enables both forward evaluation of expressions and backward gradient computation, providing a foundation for building neural networks, transformers, and other ML architectures.

---

## Overview

Automatic differentiation (autodiff) is a powerful technique that computes derivatives of functions efficiently and accurately. Unlike numerical differentiation, which approximates gradients, or symbolic differentiation, which manipulates expressions algebraically, this framework builds a **computational graph** representing all operations in a program and then calculates gradients using the chain rule.

This project implements:

- Core **node-based computation graph structures**
- Forward evaluation of expressions
- Backward gradient computation
- Standard operators commonly used in machine learning, including:
  - Element-wise operations: `Add`, `Mul`, `Div`, `ReLU`, `Sqrt`, `Power`
  - Matrix operations: `MatMul`, `Transpose`
  - Normalization and activation functions: `Softmax`, `LayerNorm`
  - Aggregations: `Mean`

---

## Key Components

### Computational Graph

The framework represents computations as a **graph of nodes**, where each node corresponds to a single operation. Each node contains:

- `op`: the operation it performs
- `inputs`: a list of input nodes
- `attrs`: optional attributes specific to the operation

Input variables are represented as `Variable` nodes, which serve as placeholders for actual data. Intermediate and output nodes are built by chaining operations, forming a directed acyclic graph.

Example:

```python
import auto_diff as ad

x1 = ad.Variable(name="x1")
x2 = ad.Variable(name="x2")
y = x1 * x2 + x1
```

This creates a computation graph for `y = x1 * x2 + x1`, which can then be evaluated or differentiated.

---

### Evaluator

The `Evaluator` class handles **forward computation** of node values. Given input values for all variables, it traverses the graph and computes outputs efficiently.  

It can also compute **gradients** by combining forward and backward passes. This allows you to calculate both the output of a function and its derivatives with respect to input variables in a single evaluation.

Example:

```python
import numpy as np

evaluator = ad.Evaluator(eval_nodes=[y])
x1_val, x2_val = np.array(2), np.array(3)
y_val = evaluator.run(input_dict={x1: x1_val, x2: x2_val})
# y_val = 8
```

---

### Gradient Computation

The framework supports automatic backward differentiation. The `gradients` function constructs a backward graph for computing derivatives of outputs with respect to input nodes.

Example:

```python
x1_grad, x2_grad = ad.gradients(output_node=y, nodes=[x1, x2])
evaluator = ad.Evaluator(eval_nodes=[y, x1_grad, x2_grad])
results = evaluator.run(input_dict={x1: x1_val, x2: x2_val})
```

This produces the gradients `dy/dx1` and `dy/dx2` alongside the output value of `y`.

---

### Operators

Implemented operators include:

- **Arithmetic**: `AddOp`, `AddByConstOp`, `MulOp`, `MulByConstOp`, `DivOp`, `DivByConstOp`, `PowerOp`
- **Matrix operations**: `MatMulOp`, `TransposeOp`
- **Activation functions**: `ReLUOp`, `SoftmaxOp`
- **Normalization**: `LayerNormOp`
- **Aggregations**: `MeanOp`
- **Utility**: `SqrtOp`

Each operator defines both a **forward computation** (`compute`) and a **backward gradient** (`gradient`), enabling flexible composition in computational graphs.

---

## Highlights

- Fully **custom autodiff implementation** without relying on frameworks like PyTorch or TensorFlow.
- Supports **vectorized and matrix operations**, making it suitable for neural network computations.
- Modular design: operators, variables, and evaluator can be extended to support new layers or activation functions.
- Can compute both **forward values** and **gradients** in a single pass.

---

## Usage

```python
import auto_diff as ad
import numpy as np

# Define variables
x = ad.Variable(name="x")
y = ad.sqrt(x) + ad.relu(x)

# Compute value and gradients
x_grad = ad.gradients(output_node=y, nodes=[x])[0]
evaluator = ad.Evaluator(eval_nodes=[y, x_grad])
results = evaluator.run(input_dict={x: np.array(4.0)})

print("Output:", results[y])
print("Gradient:", results[x_grad])
```

---

## Testing

The repository includes a set of **unit tests** to verify correctness of both forward and backward computations:

```bash
pytest tests/test_auto_diff_node_forward.py
pytest tests/test_auto_diff_node_backward.py
pytest tests/test_auto_diff_graph_forward.py
pytest tests/test_auto_diff_graph_backward.py
```

---

## Conclusion

This project demonstrates a **from-scratch implementation of automatic differentiation**, highlighting the mechanics of computational graphs, forward evaluation, and gradient propagation. It provides a flexible foundation for experimenting with custom neural network operations and exploring the internals of modern deep learning frameworks.

---
