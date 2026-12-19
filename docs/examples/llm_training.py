"""Sample measurements. Replace with the measured values and absolute checkpoint step."""
import ml_exp

with ml_exp.init(config={"lr": 0.001}) as run:
    run.log_train(step=1000, loss=3.21, lr=0.001, grad_norm=0.83, tokens_per_sec=125000)
    run.log_val(step=1000, loss=3.45, bpb=1.23)
    run.log_eval(step=1000, checkpoint_id="step-1000", scores={"accuracy": 0.85},
                 tables={"lengths": [{"length": 512, "accuracy": 0.90},
                                     {"length": 1024, "accuracy": 0.80}]})
