## Tensor Implementation

First, let's dive deeper into the implementation of the `Tensor` structure. In PyTorch this structure is defined here: 
https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/templates/TensorBody.h#L92. 

```c++
class Tensor : public TensorBase {};
```

Using `TensorBase` as the base class for `Tensor` can improve compilation efficiency, as any extension to the `Tensor` does not require recompiling  the `TensorBase`.

```c++
class TensorBase {
	intrusive_ptr<TensorImpl> impl_;
};
```

`TensorImpl` is an intrusive pointer target, which means that `Tensor` is just a reference. `TensorImpl` contains a reference counter, which will automatically release the memory when the count reaches zero. We can roughly define the details as below:

```c++
class TensorImpl {
	int dim_;
    dim_t shape_;
    dim_t stride_;
    ScalarType dtype_;
    int64_t numel_;
    intrusive_ptr<TensorStorage> storage_;
    intrusive_ptr<TensorStorage> grad_storage_;
    intrusive_ptr<GradFunction> grad_fn_;
    int64_t storage_offset_ = 0;
    bool is_contiguous_ = true;
    bool requires_grad_ = false;
    /* ... */
};
```

So, what is `TensorStorage` ? First, it's still an intrusive pointer target. Then, it contains a `DataPtr` class, which allocated on the GPU using `cuMalloc` and freed with `cuFree` when its lifecycle ends:

```c++
class TensorStorage : public intrusive_ptr_target {
    size_t size_;
    int device_;
    DataPtr ptr_;
};

class DataPtr {
    void *data_;                              // Lifetime tied to ctx_
    std::unique_ptr<void, DeleterFnPtr> ctx_; // For automatic release
}
```

And what is `GradFunction` ? We provide its definition, and it's easy to see that:
1. It requires the definition of `backward` function.
2. It references the input `TensorImpl` to prevent them from being freed during the backward computation.

```c++
class GradFunction : public intrusive_ptr_target {
public:
    virtual std::vector<Tensor> backward(Tensor grad_output) = 0;
    std::vector<Tensor> inputs;
};
```
