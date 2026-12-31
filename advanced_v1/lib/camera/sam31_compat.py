"""Local SAM 3.1 worker entry point. Keep the controller socket protocol intact."""

from functools import wraps
import inspect
import os
from pathlib import Path
import runpy
import socket
import sys


def adapt(model):
    """The base predictor unconditionally sends an option missing from multiplex."""
    init = model.init_state
    params = inspect.signature(init).parameters
    if "offload_state_to_cpu" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return False
    if (
        not {"resource_path", "offload_video_to_cpu", "async_loading_frames"}
        <= params.keys()
    ):
        raise TypeError("unknown SAM init_state signature")

    @wraps(init)
    def init_state(*args, offload_state_to_cpu=False, **kwargs):
        if offload_state_to_cpu is not False:
            raise NotImplementedError("multiplex does not support offload_state_to_cpu")
        return init(*args, **kwargs)

    model.init_state = init_state
    return True


def main(flag, worker, fd, checkpoint):
    if flag != "-I" or not sys.flags.isolated or Path(worker).name != "sam31_worker.py":
        raise ValueError("expected isolated Sam31Process invocation")
    if os.environ.get("EXPCTL_STAGE") not in {
        "sam31-review",
        "sam31-shadow",
        "adv45-lift-black",
        "adv45-lift-gray",
        "adv45-table",
        "adv45-collect",
    }:
        raise RuntimeError("requires SAM review stage")
    from sam3.model_builder import build_sam3_predictor

    serve = runpy.run_path(worker)["serve"]
    with socket.socket(fileno=int(fd)) as sock, sock.makefile("rwb") as stream:
        predictor = build_sam3_predictor(
            version="sam3.1",
            checkpoint_path=checkpoint,
            use_fa3=False,
            async_loading_frames=False,
            compile=False,
        )
        print("SAM 3.1 init adapter:", adapt(predictor.model), flush=True)
        serve(stream, predictor)


if __name__ == "__main__":
    main(*sys.argv[1:])
