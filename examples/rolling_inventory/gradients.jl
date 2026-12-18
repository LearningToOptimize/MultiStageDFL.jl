include("model.jl")

# Display derivatives at the three forecast outputs (a,b,d), or at the two
# free outgoing stock targets. Flux then multiplies by the network Jacobian.
function sample_gradients()
    record = sample_record(Xoshiro(41), 102)
    w = window_data(first(rolling_windows(record, 2)))
    workspace = support(3)
    a_b_d = [1.3, 2.4, 3.2]
    label = trajectory_plan!(workspace, 1, vcat(w.blocks...)).dual[3:end]
    function fy(x)
        f = canonical(x[1:2])
        return trajectory_value(workspace, 1, vcat(first(w.blocks), f)) - dot(label, f)
    end
    function cascade(x)
        return cascade_loss(workspace, w.blocks, (canonical(x[1:2]), rhs(x[3])))
    end
    impl = implementation_models(3; coupled=true)
    path = bind_stages(impl.parameters, w.stages)
    function tsddr(u)
        return DecisionRules.simulate_multistage(
            first(impl.models), impl.inputs, impl.outputs, path, [[INITIAL], u[1:1], u[2:2], [0.0]]
        )
    end
    targets = [2.4, 1.1]
    for (name, f, x) in (("FY", fy, a_b_d), ("Cascade", cascade, a_b_d), ("TS-DDR", tsddr, targets))
        println(name, "  loss = ", f(x), "  output gradient = ", only(Flux.gradient(f, x)))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    sample_gradients()
end
