"""Reject already-invalid streamed demonstrations at phase boundaries only."""
import torch


def reason(trace, index, start, descent, stop, retried):
    if bool(retried):
        return "grasp retry"
    if not 0 <= start < descent < stop:
        return "missing pick phase"
    hand = trace.frames[start:stop,:3]
    error = trace.targets[start:descent,:2] - hand[:descent-start,:2]
    xy = torch.linalg.vector_norm(error,dim=1)
    inside = (xy[5:] <= .015).long().cumsum(0) > 0
    # ReleaseTrace packs hand(7), fingers(2), then each object (xyz, wxyz).
    object_z = 9 + 7 * index + 2
    z = trace.frames[descent:stop,2] - trace.frames[descent:stop,object_z]
    floor = .169 if trace.order[index].startswith(("white","orange")) else .133
    if (z < floor).any():
        return "insufficient grip height"
    if (inside & (xy[5:] > .023)).any():
        return "lost alignment"
    return None
