using TensorOperations, Zygote, Optimisers, Random, LinearAlgebra
using Printf
using CSV
using DataFrames
using Optim
# -----------------------------------------------------------------
const USE_GPU = true # <--- 在这里设置 true 来使用 GPU, false 来使用 CPU

local CUDA
if USE_GPU
    try
        using CUDA
        if !CUDA.functional()
            println("CUDA.jl is not functional. Falling back to CPU.")
            global USE_GPU = false
        end
    catch e
        println("CUDA.jl not found or failed to load. Falling back to CPU. Error: $e")
        global USE_GPU = false
    end
end

# 定义设备无关的类型和函数
local DeviceArray, DeviceRandn, to_device
if USE_GPU
    println("Using GPU (CUDA).")
    DeviceArray = CuArray  # 数组类型
    DeviceRandn = CUDA.randn # 随机数函数
    to_device = cu         # "移动到设备" 的函数
else
    println("Using CPU.")
    DeviceArray = Array
    DeviceRandn = randn
    to_device = identity   # "identity" 函数什么也不做
end
# -----------------------------------------------------------------

"""
FinitePEPS struct
Holds the PEPS tensors in a 2D Matrix.
Tensor shape: (d_phys, D_right, D_up, D_left, D_down)
"""
mutable struct FinitePEPS
    rows::Int
    cols::Int
    D::Int
    d_phys::Int
    # tensors::Matrix{Array{ComplexF64}} # A 2D array of Tensors
    tensors::Matrix{<:DeviceArray{ComplexF64}} # A 2D array of Tensors

    # Constructor
    function FinitePEPS(rows::Int, cols::Int, D::Int, d_phys::Int = 2)
        tensors = _initialize_tensors(rows, cols, D, d_phys)
        new(rows, cols, D, d_phys, tensors)
    end
end

"""
Initialize random PEPS tensors with complex values.
"""
function _initialize_tensors(rows::Int, cols::Int, D::Int, d_phys::Int)
    # tensors = Matrix{Array{ComplexF64}}(undef, rows, cols)
    tensors = Matrix{DeviceArray{ComplexF64}}(undef, rows, cols)
    Random.seed!(0) # For reproducibility

    for i in 1:rows, j in 1:cols
        # Determine bond dimensions based on boundaries
        d_left = (j == 1) ? 1 : D
        d_up = (i == 1) ? 1 : D
        d_right = (j == cols) ? 1 : D
        d_down = (i == rows) ? 1 : D

        # New shape order: (d_phys, D_right, D_up, D_left, D_down)
        shape = (d_phys, d_right, d_up, d_left, d_down)
        
        # Random complex tensor initialization
        # tensors[i, j] = (randn(ComplexF64, shape)).*0.1
        tensors[i, j] = (DeviceRandn(ComplexF64, shape))
    end
    return tensors
end

"""
Flatten all tensors into a 1D vector for optimization.
"""
function flatten(peps::FinitePEPS)
    # vcat all vectorized tensors
    return vcat([vec(t) for t in peps.tensors]...)
end


"""
Reconstruct a tensor grid from flattened vector and shapes.
This is a Zygote-friendly (non-mutating) unflatten function.
"""
function _unflatten_to_tensors(flat_params::AbstractVector,
    shapes::Matrix{<:Tuple},
    rows::Int,
    cols::Int)

flat_shapes = vec(shapes)
sizes = prod.(flat_shapes)
end_indices = cumsum(sizes)
# Using view here is okay, as it's just for calculating indices
start_indices = [1; view(end_indices, 1:length(end_indices)-1) .+ 1]

# --- FIX: Remove `view` to force creation of copies ---
# This ensures tensors_list contains concrete Arrays or CuArrays
tensors_list = [
reshape(flat_params[start_indices[k] : end_indices[k]], flat_shapes[k]) # No view!
for k in 1:length(flat_shapes)
]

# This will now return Matrix{Array} or Matrix{CuArray}
return reshape(tensors_list, (rows, cols))
end

"""
Contract the 2xN PEPS to get the full state vector.
This version is fully Zygote-compatible:
1. Uses comprehensions (no `push!`).
2. Uses `dropdims` for differentiable slicing of boundary dimensions.
3. Uses `@tensor` for all contractions.
"""
function _contract_from_tensors(tensors::Matrix, 
                                rows::Int, 
                                cols::Int, 
                                d_phys::Int)
    
    if rows != 2
        throw(ValueError("This contraction method is optimized for 2 rows."))
    end

    # 1. & 2. Define MPO rows using comprehensions and `dropdims`
    
    mpo_row0 = [
        begin
            # tensors[1, j] shape: (d, Dr, 1, Dl, Dd)
            # t0 shape: (d, Dr, Dl, Dd)
            t0 = dropdims(tensors[1, j], dims=3)
            
            # Desired MPO shape: (Dl, Dr, Dd, d)
            # m0 shape: (Dl, Dr, Dd, d)
            m0 = permutedims(t0, (3, 2, 4, 1))
            m0 # Return m0
        end
        for j in 1:cols
    ]

    mpo_row1 = [
        begin
            # tensors[2, j] shape: (d, Dr, Du, Dl, 1)
            # t1 shape: (d, Dr, Du, Dl)
            t1 = dropdims(tensors[2, j], dims=5)

            # Desired MPO shape: (Dl, Du, Dr, d)
            # m1 shape: (Dl, Du, Dr, d)
            m1 = permutedims(t1, (4, 3, 2, 1))
            m1 # Return m1
        end
        for j in 1:cols
    ]

    # 3. Contract the two MPOs vertically using a comprehension
    combined_mpo = [
        begin
            # mpo0 shape: (Dl, Dr, Dd, d0)
            # mpo1 shape: (DL, DU, DR, d1)
            # Contract Dd with DU
            @tensor C_j[l0, r0, p0, l1, r1, p1] := mpo_row0[j][l0, r0, d, p0] * mpo_row1[j][l1, d, r1, p1]
            
            # Reorder and reshape
            Dl, Dr, d0, DL, DR, d1 = size(C_j)
            C_j = permutedims(C_j, (1, 4, 2, 5, 3, 6))
            C_j = reshape(C_j, (Dl * DL, Dr * DR, d0 * d1))
            C_j # Return C_j
        end
        for j in 1:cols
    ]

    # 4. Contract the final MPO horizontally
    
    # Use dropdims to slice the first tensor (differentiable)
    # combined_mpo[1] shape: (1, D_r, d_phys)
    state = dropdims(combined_mpo[1], dims=1) # Shape: (D_r, d_phys_0)

    for j in 2:cols
        Cj = combined_mpo[j] # Shape: (D_l, D_r, d_j)
        
        @tensor new_state[d_prev, D_r_new, d_j] := state[D_l_prev, d_prev] * Cj[D_l_prev, D_r_new, d_j]
        
        new_state = permutedims(new_state, (2, 1, 3))
        
        # Re-bind `state`, which is Zygote-friendly
        state = reshape(new_state, (size(new_state, 1), :))
    end

    # Final state shape is (1, d_total), squeeze to (d_total)
    # state_vector_combined_phys = state[1, :]
    state_vector_combined_phys = dropdims(state, dims=1)
    
    # 5. Un-merge and transpose physical indices
    final_shape = tuple(fill(d_phys, 2 * cols)...)
    state_tensor = reshape(state_vector_combined_phys, final_shape)
    
    row0_indices = 1:2:2*cols
    row1_indices = 2:2:2*cols
    
    state_tensor_correct_order = permutedims(state_tensor, (row0_indices..., row1_indices...))
    
    return vec(state_tensor_correct_order)
end



"""
Normalizes each tensor represented by the flattened parameters in-place.
"""
function normalize_tensors!(params::AbstractVector,
                            shapes::Matrix{<:Tuple},
                            rows::Int,
                            cols::Int)

    # We need a way to modify the tensors derived from params.
    # Zygote might interfere if we directly modify the result of _unflatten_to_tensors.
    # Let's perform unflattening, normalization, and re-flattening carefully.

    # 1. Unflatten (using the existing non-mutating function)
    #    This creates copies, which is what we want here.
    tensors_matrix = _unflatten_to_tensors(params, shapes, rows, cols)

    # 2. Normalize each tensor
    #    We iterate through the matrix of tensors.
    #    Use Zygote.dropgrad to avoid Zygote trying to differentiate through norm calculation
    #    during the update step itself (though it might be okay here).
    #    It's generally safer outside the gradient computation path.
    current_idx = 1
    for i in 1:rows, j in 1:cols
        tensor = tensors_matrix[i, j]
        # Use Zygote.dropgrad if you encounter issues with AD tracking the norm
        # norm_T = Zygote.dropgrad(norm(tensor))
        norm_T = norm(tensor)
        epsilon = 1e-12 # Prevent division by zero

        # Normalize the tensor (creates a normalized copy)
        normalized_tensor = tensor / (norm_T + epsilon)

        # Update the matrix with the normalized version
        tensors_matrix[i, j] = normalized_tensor

        # --- Re-flatten the normalized tensor back into `params` in-place ---
        tensor_size = length(tensor)
        # Directly modify the section of `params` corresponding to this tensor
        # Use vec() to ensure correct element order
        params[current_idx : (current_idx + tensor_size - 1)] .= vec(normalized_tensor)
        current_idx += tensor_size
        # ------------------------------------------------------------------
    end
    # The `params` vector has now been modified in-place
    return nothing # Function modifies params!
end


"""
L2 distance loss function: L = || |peps> - |target> ||^2
This function chains the unflattening and contraction.
"""

# function loss_fn(params::AbstractVector, 
#                  target_vector::AbstractVector,
#                  shapes::Matrix{<:Tuple}, 
#                  rows::Int, 
#                  cols::Int, 
#                  d_phys::Int)
#     normalize_tensors!(params, shapes, rows, cols)
#     # 1. Unflatten params to tensors
#     tensors = _unflatten_to_tensors(params, shapes, rows, cols)
    
#     # 2. Contract (this function is differentiable)
#     peps_vector = _contract_from_tensors(tensors, rows, cols, d_phys)
    
#     # 3. Calculate loss
    
#     # ||p||^2
#     norm_p_sq = real(peps_vector' * peps_vector) 
    
#     # <t|p>
#     overlap = target_vector' * peps_vector
    
#     # |<t|p>|^2
#     abs2_overlap = abs2(overlap)
    
#     # Add a small epsilon for numerical stability in case norm_p_sq is zero
#     epsilon = 1e-12 
    
#     # F = |<t|p>|^2 / (||t||^2 * ||p||^2)
#     fidelity = abs2_overlap / (norm_p_sq + epsilon) # We assume ||t||=1
    
#     loss = 1.0 - fidelity
#     return loss
# end
"""
Use normalized fidelity loss: L = 1 - |<t|p/||p||>|^2
"""
function loss_fn(params::AbstractVector,
                 target_vector::AbstractVector,
                 shapes::Matrix{<:Tuple},
                 rows::Int,
                 cols::Int,
                 d_phys::Int)

    tensors = _unflatten_to_tensors(params, shapes, rows, cols)
    peps_vector = _contract_from_tensors(tensors, rows, cols, d_phys)

    epsilon = 1e-12
    norm_p = norm(peps_vector) + epsilon
    normalized_peps_vector = peps_vector / norm_p
    overlap_normalized = target_vector' * normalized_peps_vector
    fidelity_normalized = abs2(overlap_normalized)

    loss = 1.0 - fidelity_normalized
    # Ensure real output for Optim/Zygote
    # (Although fidelity_normalized should be real, belt-and-suspenders)
    return real(loss)
end
