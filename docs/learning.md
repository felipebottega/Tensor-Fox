# Tensor learning

**Download runnable Python examples:** {download}`tfx_classification.py <scripts/tfx_classification.py>`

Tensor Fox includes a separate `TensorLearning` module for experimental classification models using tensor decompositions. The original research is developed in chapter 5 of the author's thesis. These routines are different from the general-purpose CPD solver and should be evaluated on held-out data before being used in an application.

```python
import TensorFox.TensorLearning as tl
```

## MLSVD-based classification

Suppose a dataset has $C$ classes, $m$ samples per class and $n$ features per sample. Organize the labeled data as a tensor of shape `(m, n, C)`, the convention used by the current implementation. The third mode identifies the class.

```{figure} images/learning.svg
:alt: Three groups of labeled samples form class slices, then MLSVD projects features to a reduced space and compares an unseen sample with each class subspace.

The MLSVD classification workflow: compress the training tensor and classify a new point by its distance to the learned subspaces.
```

The training routine obtains a compressed representation of the class slices. The prediction routine projects a new feature vector into the retained feature subspace and selects the class whose subspace gives the smallest residual.

### A small self-contained example

Use balanced training classes to construct the tensor directly. This makes the data split and class ordering explicit and avoids augmentation in this example.

```python
import numpy as np
import TensorFox as tfx
import TensorFox.TensorLearning as tl

rng = np.random.default_rng(15)
# Two classes with different dominant feature directions.
X0 = rng.normal(size=(40, 4)) * [3, 1, 0.2, 0.2]
X1 = rng.normal(size=(40, 4)) * [0.2, 0.2, 3, 1]

# Reserve 10 samples from each class for evaluation.
T = np.stack([X0[:30], X1[:30]], axis=2)
X_test = np.vstack([X0[30:], X1[30:]])
y_test = np.repeat([0, 1], 10)

options = tfx.make_options()
options.num_threads = 1
options.svd_n_components = 6
options.trunc_dims = [6, 4, 2]  # preserve all class directions
options.tol_mlsvd = 0
F, U2, success = tl.mlsvd_train(T, 4, options)
if not success:
    raise RuntimeError('Training did not preserve the class mode')

predictions = tl.mlsvd_predictions(X_test, F, U2, p=0.8)
print('Held-out accuracy:', np.mean(predictions == y_test))
```

The value `p` controls the retained singular-value fraction in the class-subspace calculation. The current prediction code uses the sum of singular values, not their squared energy. Tune it on validation data, not on the test set. The training routine requires that all class directions be retained. In particular, check `success` and preserve the third mode when selecting `trunc_dims`.

`data2tens` is available for organizing and augmenting data by class. It expects integer class indices starting at zero and assumes every class has samples. Inspect the returned dimensions and labels. Always split the data before augmentation or fitting normalization/PCA to avoid leakage between training and evaluation sets.

## CPD-based classification

The CPD-based model represents the weights associated with each class by a low-rank tensor. Its score is built from products of dot products between an input vector and factor vectors (columns of the CPD factor matrices), followed by a nonlinear activation. It can express high-order feature interactions without storing a full dense weight tensor.

The module's main workflow is:

1. Fit normalization on training inputs using `normalization` and retain the returned statistics.
2. Call `prepare_data` for PCA and a bias coordinate and apply the same transformation to validation inputs using `norm_pca`.
3. Initialize the model with `init_W(m, L, n, R)`, where `m` is the class count, `L` the weight tensor order, `n` the transformed input dimension and `R` the model rank.
4. Train with `cpd_train`, passing the training and validation arrays, labels and initial weights.
5. Evaluate raw held-out inputs using `cpd_test` and predict using `cpd_predictions`, passing the learned PCA and normalization quantities.

Hyperparameters include the learning rate `alpha`, decay `alpha_decay`, regularization `Lambda`, epochs, batch size, norm constraint and dropout. Model rank is a capacity choice, not necessarily the tensor rank of the data itself. `simplify_model` attempts to reduce the ranks of trained weight tensors. Validate predictive quality again after simplification.

The following notebooks contain the full original workflows on handwritten digits and require the corresponding Kaggle dataset files:

- [Digit recognition with CPD](https://github.com/felipebottega/Tensor-Fox/blob/master/examples/digit_recognizer_cpd.ipynb)
- [Digit recognition with MLSVD](https://github.com/felipebottega/Tensor-Fox/blob/master/examples/digit_recognizer_mlsvd.ipynb)

The notebooks are historical examples. Their results and tuned hyperparameters are not universal, and their datasets are not included in the Python package.
