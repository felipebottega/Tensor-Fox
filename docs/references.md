# References and citation

## Tensor Fox

Tensor Fox originated in the following doctoral thesis, which provides the mathematical foundations of the library and its original numerical experiments:

**Felipe Bottega Diniz.** *Tensor decompositions and algorithms, with applications to tensor learning.* PhD thesis, Programa de Pós-Graduação em Matemática, Universidade Federal do Rio de Janeiro (UFRJ), November 2019. Advisor: Gregorio Malajovich.

[Thesis (UFRJ)](https://www.pgmat.im.ufrj.br/index.php/pt-br/teses-e-dissertacoes/teses/2019-1/281-tensor-decompositions-and-algorithms-with-applications-to-tensor-learning/file)

| Thesis chapter | Relevant material |
| --- | --- |
| Introduction | Gaussian mixtures, topic models and function approximation |
| 1 – Basic notions | Tensor algebra, CPD, rank and geometry |
| 2 – Tensor compression | Unfoldings, multilinear rank, Tucker and MLSVD |
| 3 – Gauss–Newton algorithm | Nonlinear least squares, damping, matrix structure |
| 4 – Computational experiments | Tensor Fox pipeline, TT-CPD, initialization, conditioning and comparisons |
| 5 – Tensor learning | CPD and MLSVD classification |

The software has evolved since 2019, especially its sparse and disk-backed algorithms. The thesis is a theoretical and historical reference; use the current software documentation for supported input formats and default settings.

If you use Tensor Fox in research, a possible citation is:

```bibtex
@phdthesis{diniz2019tensor,
  author = {Diniz, Felipe Bottega},
  title = {Tensor Decompositions and Algorithms, with Applications to Tensor Learning},
  school = {Universidade Federal do Rio de Janeiro},
  year = {2019}
}
```

Also report the exact Tensor Fox version or Git commit used in the experiment and link to the [source repository](https://github.com/felipebottega/Tensor-Fox).

## Further reading

- T. G. Kolda and B. W. Bader. *Tensor Decompositions and Applications*. SIAM Review 51(3), 455–500, 2009. [DOI](https://doi.org/10.1137/07070111X).
- V. de Silva and L.-H. Lim. *Tensor Rank and the Ill-Posedness of the Best Low-Rank Approximation Problem*. SIAM Journal on Matrix Analysis and Applications 30(3), 1084–1127, 2008. [DOI](https://doi.org/10.1137/06066518X).
- C. J. Hillar and L.-H. Lim. *Most Tensor Problems Are NP-Hard*. Journal of the ACM 60(6), Article 45, 2013. [DOI](https://doi.org/10.1145/2512329).
- L. De Lathauwer, B. De Moor and J. Vandewalle. *A Multilinear Singular Value Decomposition*. SIAM Journal on Matrix Analysis and Applications 21(4), 1253–1278, 2000. [DOI](https://doi.org/10.1137/S0895479896305696).
- N. Vannieuwenhoven, R. Vandebril and K. Meerbergen. *A New Truncation Strategy for the Higher-Order Singular Value Decomposition*. SIAM Journal on Scientific Computing 34(2), A1027–A1052, 2012.
- A. H. Phan, P. Tichavský and A. Cichocki. *Low Complexity Damped Gauss–Newton Algorithms for CANDECOMP/PARAFAC*. SIAM Journal on Matrix Analysis and Applications 34(1), 126–147, 2013.
- I. V. Oseledets. *Tensor-Train Decomposition*. SIAM Journal on Scientific Computing 33(5), 2295–2317, 2011. [DOI](https://doi.org/10.1137/090752286).
- N. Halko, P. G. Martinsson and J. A. Tropp. *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions*. SIAM Review 53(2), 217–288, 2011. [DOI](https://doi.org/10.1137/090771806).
- B. Savas and L. Eldén. *Handwritten digit classification using higher order singular value decomposition*. Pattern Recognition 40(3), 993–1003, 2007.

## Software, datasets and license

[GitHub repository](https://github.com/felipebottega/Tensor-Fox) · [PyPI package](https://pypi.org/project/TensorFox/) · [FROSTT sparse tensor collection](https://frostt.io/) · [GPL-3.0 license](https://github.com/felipebottega/Tensor-Fox/blob/master/LICENSE)

The conceptual figures in this manual are explanatory diagrams. The tensor intuition and tensor-train images and the illustrative example assets come from the Tensor Fox repository. Published performance figures are identified with their original experimental setting in [Benchmarks](benchmarks.md).
