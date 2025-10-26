# --- Main Function (Modified) ---
function main()
    args = parse_commandline()

    # Setup device based on parsed argument *after* parsing
    setup_device(args["use_gpu"])

    # Extract parameters from args
    D = args["D"]
    ROWS = args["rows"]
    COLS = args["cols"]
    D_PHYS = 2 # Assuming this is fixed
    STEPS = args["steps"]
    INIT_SCALE = args["init_scale"]
    H5_FILE = args["h5file"]
    H5_KEY = args["h5key"]
    H5_SLICE = args["h5slice"]
    OUTFILE_PREFIX = args["outfile_prefix"]

    println("Running PEPS Optimization with parameters:")
    println("  D = $D, Rows = $ROWS, Cols = $COLS, Steps = $STEPS")
    println("  Init Scale = $INIT_SCALE, H5 File = $H5_FILE, Key = $H5_KEY, Slice = $H5_SLICE")

    # --- Load Target Data ---
    println("Loading target data...")
    local target_vector
    try
        h5open(H5_FILE, "r") do f
            if !haskey(f, H5_KEY) error("Key '$H5_KEY' not found in '$H5_FILE'.") end
            dataset = f[H5_KEY]
            dims = ndims(dataset)
            slice_indices = Union{Colon, Int}[: for _=1:dims] # Start with all colons
            if dims < 3 error("Dataset '$H5_KEY' must have at least 3 dimensions for slicing.") end
            if H5_SLICE < 1 || H5_SLICE > size(dataset, dims) # Use last dim for slicing
                error("Slice index $H5_SLICE is out of bounds for dataset '$H5_KEY' (size $(size(dataset))).")
            end
            slice_indices[dims] = H5_SLICE # Assume slice is along the last dimension
            data_matrix = read(dataset, slice_indices...)
            println("Successfully read slice $H5_SLICE from '$H5_KEY', size: $(size(data_matrix))")

            expected_shape = (256, 256) # Assuming this is fixed
            if size(data_matrix) != expected_shape error("Data slice shape is $(size(data_matrix)), expected $expected_shape.") end

            complex_data_matrix = ComplexF64.(data_matrix)
            target_shape = tuple(fill(D_PHYS, ROWS * COLS)...)
            target_tensor = reshape(complex_data_matrix, target_shape)
            target_vector = vec(target_tensor)
            target_vector ./= norm(target_vector)
            println("Target vector loaded and normalized.")
            target_vector = to_device(target_vector)
        end
    catch e
        println("Error loading HDF5 file: $e"); return
    end
    println("Target vector shape: $(size(target_vector))")

    # --- PEPS Initialization ---
    println("Initializing $ROWS x $COLS PEPS (D=$D)...")
    # Need to properly pass init_scale to the constructor or modify _initialize_tensors call
    # Let's modify the constructor call slightly for clarity:
    function FinitePEPS_with_scale(rows, cols, D, d_phys, init_scale)
        peps = FinitePEPS(rows, cols, D, d_phys) # Creates with default scale first
        peps.tensors = _initialize_tensors(rows, cols, D, d_phys, init_scale) # Re-initialize with correct scale
        return peps
    end
    peps_template = FinitePEPS_with_scale(ROWS, COLS, D, D_PHYS, INIT_SCALE)
    initial_params = flatten(peps_template)
    shapes_list = [size(t) for t in peps_template.tensors]
    shapes_matrix = reshape(shapes_list, (ROWS, COLS))
    println("Total parameters: $(length(initial_params))")

    # --- Optimization ---
    params = to_device(copy(initial_params))

    objective_func = p -> loss_fn(p, target_vector, shapes_matrix, ROWS, COLS, D_PHYS)

    function gradient_func!(storage, p)
        grads = Zygote.gradient(objective_func, p)[1]
        if isnothing(grads)
            println("Warning: Zygote returned `nothing` gradient. Filling with NaNs.")
            storage .= NaN
        elseif any(isnan, grads) || any(isinf, grads)
             println("Warning: NaN or Inf detected in gradients. Grad norm: $(norm(grads))")
             storage .= grads
        else
             storage .= grads
        end
    end

    optim_options = Optim.Options(
        iterations = STEPS,
        show_trace = true,
        f_reltol = 1e-8,
        g_tol = 1e-8
    )

    println("Starting optimization with LBFGS (Zygote gradient)...")
    local result
    try
        result = Optim.optimize( objective_func, gradient_func!, params, LBFGS(), optim_options )
    catch e
         println("Error during Optim.optimize: $e"); showerror(stdout, e, catch_backtrace()); return
    end

    println("Optimization finished.")
    Optim.show(result)
    final_params = Optim.minimizer(result)
    final_loss = Optim.minimum(result) # Get the final loss value from Optim

    # --- Results ---
    function unflatten_to_peps(flat_params, peps_template::FinitePEPS)
        current_D = peps_template.D
        tensors = _unflatten_to_tensors(flat_params, reshape([size(t) for t in peps_template.tensors], (ROWS, COLS)), ROWS, COLS)
        final_peps = FinitePEPS(ROWS, COLS, current_D, D_PHYS)
        final_peps.tensors = tensors
        return final_peps
    end

    function contract(peps::FinitePEPS)
        return _contract_from_tensors(peps.tensors, peps.rows, peps.cols, peps.d_phys)
    end

    peps_final = unflatten_to_peps(final_params, peps_template)
    final_peps_vector = contract(peps_final)
    final_norm = norm(final_peps_vector)
    final_overlap = target_vector' * final_peps_vector
    final_fidelity = if final_norm^2 > 1e-12 abs2(final_overlap) / (1.0 * final_norm^2) else 0.0 end

    println("\nFinal PEPS: $ROWS x $COLS, D=$D, d_phys=$D_PHYS")
    println("Final PEPS norm: $(@sprintf("%.6f", final_norm))")
    println("Final Fidelity: $(@sprintf("%.8f", final_fidelity))")
    println("Final Loss (1-Fidelity): $(@sprintf("%.8f", final_loss))")

    # --- Save Data ---
    output_filename = "$(OUTFILE_PREFIX)_D=$(D)_R=$(ROWS)_C=$(COLS)_S=$(STEPS)_IS=$(INIT_SCALE).csv"
    try
        # Create a DataFrame with parameters and results
        df_results = DataFrame(
            D = D,
            Rows = ROWS,
            Cols = COLS,
            Steps = STEPS,
            InitScale = INIT_SCALE,
            FinalFidelity = final_fidelity,
            FinalNorm = final_norm,
            FinalLoss = final_loss,
            H5File = H5_FILE,
            H5Key = H5_KEY,
            H5Slice = H5_SLICE,
            GPUsed = USE_GPU_ARG[] && setup_device(true) # Re-check if GPU ended up being used
        )
        CSV.write(output_filename, df_results)
        println("Results saved to $output_filename")
    catch e
        println("Error saving results to CSV ($output_filename): $e")
    end
end

# Run the main function if script is executed directly
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end