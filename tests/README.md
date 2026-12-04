# Tests description

Run the script `make_tests.py` within an environment with Tensor Fox installed. This script runs several routines of Tensor Fox:

	- It computes the CPD for a fixed tensor with different set of options
	- It computes the CPD of a high order tensor using the Tensor Train method, also with different set of options
	- It tests the condition number routines and its associated inequality
	- It computes the CPD of a high order sparse tensor, using sparse techniques  

The sparse tensor test also exercises out-of-core MLSVD with the included files `sparse_data.npy`, `sparse_idxs.npy` and 
`sparse_dims.npy`. It loads the values and coordinates with `np.load(..., mmap_mode='r')`, forces external sorting with small
chunks, and checks the resulting CPD against the original tensor.
