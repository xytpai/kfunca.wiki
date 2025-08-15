`TensorIterator` is a helper or abstraction that lets you easily loop over (iterate through) elements of one or more tensors, handling all the complicated stuff for you — like broadcasting, type promotion, and memory strides.

### Binary Add Operator

For binary add operator, we only need to construct a `TensorIterator` and pass it as input to the kernel.

```c++
Tensor &add_out(Tensor &out, const Tensor &left, const Tensor &right) {
    auto iter = TensorIterator().add_output(out).add_input(left).add_input(right).build_for_loops();
    add_kernel(iter);
    return out;
}
```

### Build a TensorIterator

The member variables of `TensorIterator` can be simply accessed using the following:

```c++
class TensorIterator {
    Tensor *tensors_[MAX_TENSORS];
    TensorProp tensor_props_[MAX_TENSORS];
    void *data_ptr_[MAX_TENSORS];

    int64_t shape_[MAX_TENSOR_DIMS];
    int64_t stride_bytes_[MAX_TENSORS][MAX_TENSOR_DIMS];
    int64_t perm_[MAX_TENSOR_DIMS];
    int64_t view_offsets_[MAX_TENSOR_DIMS];
    
    int common_device_ = -1;
    int num_outputs_ = 0;
    int num_inputs_ = 0;
    int num_tensors_ = 0;
    int ndim_ = 0;
    bool resize_outputs_ = true;
    bool accumulate_ = false;
    bool final_output_ = true;
    bool is_reduction_ = false;
    bool check_mem_overlap_ = true;
    int64_t reduce_dim_ = 0;
    ScalarType common_dtype_ = ScalarType::Undefined;
};
```

When using build to construct a `TensorIterator`, the process will roughly go through the following steps:

```c++
TensorIterator &TensorIterator::build() {
    // check whether all defined tensors are in the same device, then update common_device_
    check_and_compute_common_device();
    // check whether all defined tensors have the same dim, then update ndim_
    check_and_compute_dim();
    // infer common_dtype from input tensors
    compute_common_dtype();
    // atomatic output allocation for reduction
    allocate_reduction_output_if_need();
    // set is_output and is_read_write flags on appropriate tensors
    mark_outputs();
    // check that the defined outputs have no internal overlap
    // and do not share memory with inputs
    check_mem_overlaps();
    // compute and check the broadcasted shape through input tensors
    compute_broadcasted_shape();
    // mark outputs for resizing if necessary
    mark_resize_outputs();
    // compute each defined tensor's stride after broadcasting
    compute_broadcasted_strides();
    // re-order dimensions to improve coalescing
    reorder_dimensions();
    // allocate the output tensor if it's not provided
    allocate_outputs();
    // coalesce adjacent dimensions when possible
    coalesce_dimensions();
    // update data_ptr_
    update_data_pointers();
    return *this;
}
```

### Compute Broadcasted Shape

`TensorIterator::shape_` is inferred based on all the input tensors, which means that all inputs must be broadcastable to a single shape.

```c++
void TensorIterator::compute_broadcasted_shape() {
    for (int i = ndim_ - 1; i >= 0; --i) {
        bool is_first = true;
        int64_t sz;
        for (int j = 0; j < num_tensors_; ++j) {
            if (!tensors_[j]->defined()) continue;
            if (is_first) {
                sz = tensors_[j]->shape(i);
                is_first = false;
            } else {
                auto sz_ = tensors_[j]->shape(i);
                CHECK_FAIL(sz == sz_ || sz == 1 || sz_ == 1);
                sz = sz == 1 ? sz_ : sz;
            }
        }
        shape_[i] = sz;
    }
}
```

### Compute Broadcasted Stride

If a dimension is broadcastable, we only need to set its stride to 0.

```c++
void TensorIterator::compute_broadcasted_strides() {
    for (int id = 0; id < num_tensors_; ++id) {
        auto t = tensors_[id];
        if (!t->defined()) continue;
        auto element_size_in_bytes = t->element_size_in_bytes();
        for (int i = ndim_ - 1; i >= 0; --i) {
            if (t->shape(i) == 1 && shape_[i] != 1) {
                stride_bytes_[id][i] = 0;
            } else {
                stride_bytes_[id][i] = t->stride(i) * element_size_in_bytes;
            }
        }
    }
}
```

### Reorder Dimensions

We move the fast-moving dimension to the front to facilitate subsequent coalescing operations.

```c++
void TensorIterator::reorder_dimensions() {
    // initialize perm with n-1, n-2, ..., 1, 0
    for (int i = ndim_ - 1, ct = 0; i >= 0; --i) {
        perm_[ct++] = i;
    }

    // returns 1 if the dim0 should come after dim1, -1 if dim0 should come
    // before dim1, and 0 if the comparison is ambiguous.
    auto should_swap = [&](size_t dim0, size_t dim1) {
        for (int arg = 0; arg < num_tensors_; ++arg) {
            // ignore undefined or incorrectly sized tensors
            if (!tensors_[arg]->defined() || tensor_props_[arg].will_resize) {
                continue;
            }
            int64_t stride0 = stride_bytes_[arg][dim0];
            int64_t stride1 = stride_bytes_[arg][dim1];
            if (stride0 == 0 || stride1 == 0) {
                // move on to the next input if one of the dimensions is broadcasted
                continue;
            } else if (stride0 < stride1) {
                return -1;
            } else if (stride0 > stride1) {
                return 1;
            } else {
                // for equal strides, the dimension with smaller size goes front
                auto t_dim0 = shape_[dim0];
                auto t_dim1 = shape_[dim1];
                // return only if dimensions should be swapped, otherwise move on to the next tensor
                if (t_dim0 > t_dim1) {
                    return 1;
                }
            }
        }
        return 0;
    };

    // insertion sort with support for ambiguous comparisons
    for (int i = 1; i < ndim_; ++i) {
        int dim1 = i;
        for (int dim0 = i - 1; dim0 >= 0; dim0--) {
            int comparison = should_swap(perm_[dim0], perm_[dim1]);
            if (comparison > 0) {
                std::swap(perm_[dim0], perm_[dim1]);
                dim1 = dim0;
            } else if (comparison < 0) {
                break;
            }
        }
    }

    permute_dimensions();
}
```

Besides, another reason for moving the fast-moving dimension to the front is that it allows us to easily write unrolled loops during offset calculation:

```c++
class OffsetCalculator {
    HOST_DEVICE offset_type get(index_t linear_idx) const {
        offset_type offsets;
#pragma unroll
        for (int arg = 0; arg < NARGS; arg++) {
            offsets[arg] = 0;
        }

#pragma unroll
        for (int dim = 0; dim < MAX_TENSOR_DIMS; ++dim) {
            if (dim == dims) {
                break;
            }
            auto divmod = sizes_[dim].divmod(linear_idx);
            linear_idx = divmod.div;

#pragma unroll
            for (int arg = 0; arg < NARGS; arg++) {
                offsets[arg] += divmod.mod * strides_[dim][arg];
            }
        }
        return offsets;
    }
};
```

### Coalesce Dimensions

To reduce the number of loops for offset calculation, we can coalesce dimensions.

```c++
void TensorIterator::coalesce_dimensions() {
    if (ndim_ <= 1) return;
    // We can coalesce two adjacent dimensions if either dim has size 1 or if:
    // shape[n] * stride[n] == stride[n + 1].
    auto can_coalesce = [&](int dim0, int dim1) {
        auto shape0 = shape_[dim0];
        auto shape1 = shape_[dim1];
        if (shape0 == 1 || shape1 == 1) {
            return true;
        }
        for (int i = 0; i < num_tensors_; ++i) {
            auto stride0 = stride_bytes_[i][dim0];
            auto stride1 = stride_bytes_[i][dim1];
            if (shape0 * stride0 != stride1) {
                return false;
            }
        }
        return true;
    };

    // replace each operands stride at dim0 with its stride at dim1
    auto replace_stride = [&](int dim0, int dim1) {
        for (int i = 0; i < num_tensors_; ++i) {
            stride_bytes_[i][dim0] = stride_bytes_[i][dim1];
        }
    };

    int prev_dim = 0;
    for (int dim = 1; dim < ndim_; ++dim) {
        if (can_coalesce(prev_dim, dim)) {
            if (shape_[prev_dim] == 1) {
                replace_stride(prev_dim, dim);
            }
            shape_[prev_dim] *= shape_[dim];
        } else {
            prev_dim++;
            if (prev_dim != dim) {
                replace_stride(prev_dim, dim);
                shape_[prev_dim] = shape_[dim];
            }
        }
    }

    ndim_ = prev_dim + 1;
}
```
